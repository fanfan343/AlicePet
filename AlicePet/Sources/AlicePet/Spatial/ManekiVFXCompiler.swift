import Foundation
import Metal
import simd

/// Deterministic Swift JSON-to-MSL compiler for `maneki-vfx/0` material node graphs and
/// analytical formula-of-time particle shaders.
///
/// Compiles declarative JSON node graphs (`shape`, `fresnel`, `mask`, `noise`, `math`, `remap`,
/// `erode`, `gradient_map`) into guaranteed-valid Metal Shading Language (MSL) via
/// `device.makeLibrary(source:)` and caches pipelines by content hash.
@MainActor
final class ManekiVFXCompiler {
    struct CompiledMaterial {
        let pipelineAddMSAA: MTLRenderPipelineState
        let pipelineAddSingle: MTLRenderPipelineState
        let pipelineMixMSAA: MTLRenderPipelineState
        let pipelineMixSingle: MTLRenderPipelineState
        let erodeCurve: ManekiCurve?
        let generatedMSL: String
    }

    private let device: MTLDevice
    private let colorFormat: MTLPixelFormat
    private let depthFormat: MTLPixelFormat
    private var materialCache: [String: CompiledMaterial] = [:]

    // Shared analytical particle pipelines (3D + 2D, Add + Mix, MSAA + Single)
    private(set) var particleAddMSAA: MTLRenderPipelineState?
    private(set) var particleAddSingle: MTLRenderPipelineState?
    private(set) var particleMixMSAA: MTLRenderPipelineState?
    private(set) var particleMixSingle: MTLRenderPipelineState?

    init(device: MTLDevice, colorFormat: MTLPixelFormat = .bgra8Unorm, depthFormat: MTLPixelFormat = .depth32Float) {
        self.device = device
        self.colorFormat = colorFormat
        self.depthFormat = depthFormat
    }

    func ensureParticlePipelines() throws {
        if particleAddMSAA != nil { return }
        let lib = try device.makeLibrary(source: Self.particleMSLSource, options: nil)
        guard let vs = lib.makeFunction(name: "mvfx_particle_vs"),
              let fs = lib.makeFunction(name: "mvfx_particle_fs") else {
            throw NSError(domain: "AlicePet.ManekiVFX", code: 1, userInfo: [NSLocalizedDescriptionKey: "Failed to load particle shaders"])
        }
        particleAddMSAA = try makePipeline(vs: vs, fs: fs, sampleCount: 4, isMixBlend: false)
        particleAddSingle = try makePipeline(vs: vs, fs: fs, sampleCount: 1, isMixBlend: false)
        particleMixMSAA = try makePipeline(vs: vs, fs: fs, sampleCount: 4, isMixBlend: true)
        particleMixSingle = try makePipeline(vs: vs, fs: fs, sampleCount: 1, isMixBlend: true)
    }

    func compileMaterial(
        spec: ManekiMaterialSpec?,
        palette: [String: String],
        cacheKey: String
    ) throws -> CompiledMaterial {
        if let cached = materialCache[cacheKey] {
            return cached
        }

        let (msl, erodeCurve) = emitMaterialMSL(spec: spec, palette: palette)
        let lib = try device.makeLibrary(source: msl, options: nil)
        guard let vs = lib.makeFunction(name: "mvfx_mesh_vs"),
              let fs = lib.makeFunction(name: "mvfx_mesh_fs") else {
            throw NSError(domain: "AlicePet.ManekiVFX", code: 2, userInfo: [NSLocalizedDescriptionKey: "Compiled VFX MSL missing entrypoints"])
        }

        let compiled = CompiledMaterial(
            pipelineAddMSAA: try makePipeline(vs: vs, fs: fs, sampleCount: 4, isMixBlend: false),
            pipelineAddSingle: try makePipeline(vs: vs, fs: fs, sampleCount: 1, isMixBlend: false),
            pipelineMixMSAA: try makePipeline(vs: vs, fs: fs, sampleCount: 4, isMixBlend: true),
            pipelineMixSingle: try makePipeline(vs: vs, fs: fs, sampleCount: 1, isMixBlend: true),
            erodeCurve: erodeCurve,
            generatedMSL: msl
        )
        materialCache[cacheKey] = compiled
        return compiled
    }

    // MARK: - JSON Material Node Graph -> MSL Code Generator

    private func emitMaterialMSL(spec: ManekiMaterialSpec?, palette: [String: String]) -> (String, ManekiCurve?) {
        var bodyLines: [String] = []
        var vec3Nodes = Set<String>()
        var floatNodes = Set<String>(["life", "time"])
        var erodeCurve: ManekiCurve?

        func safeID(_ raw: String) -> String {
            let cleaned = raw.map { ($0.isLetter || $0.isNumber || $0 == "_") ? $0 : "_" }
            let s = String(cleaned)
            return "n_\(s.isEmpty ? "v" : s)"
        }

        func resolveFloatArg(_ arg: ManekiScalarOrNode?, fallback: Float = 0.0) -> String {
            guard let arg else { return fmt(fallback) }
            switch arg {
            case .scalar(let f):
                return fmt(f)
            case .node(let name):
                if name == "life" { return "u.params.x" }
                if name == "time" { return "u.cameraPosAndTime.w" }
                if vec3Nodes.contains(name) { return "dot(\(safeID(name)), float3(0.3333))" }
                if floatNodes.contains(name) { return safeID(name) }
                return fmt(fallback)
            }
        }

        func resolveFloatName(_ name: String?, fallback: Float = 0.0) -> String {
            guard let name else { return fmt(fallback) }
            if name == "life" { return "u.params.x" }
            if name == "time" { return "u.cameraPosAndTime.w" }
            if vec3Nodes.contains(name) { return "dot(\(safeID(name)), float3(0.3333))" }
            if floatNodes.contains(name) { return safeID(name) }
            return fmt(fallback)
        }

        for node in spec?.nodes ?? [] {
            let varName = safeID(node.id)
            switch node.op.lowercased() {
            case "shape":
                let shapeKind = (node.shape ?? "glow").lowercased()
                let rad = max(node.radius ?? 1.0, 0.05)
                let thick = max(node.thickness ?? 0.4, 0.02)
                let pts = max(node.points ?? 4.0, 2.0)
                switch shapeKind {
                case "star":
                    bodyLines.append("float \(varName) = mvfx_shape_star(in.uv, \(fmt(pts)), \(fmt(rad)), \(fmt(thick)));")
                case "ring":
                    bodyLines.append("float \(varName) = mvfx_shape_ring(in.uv, \(fmt(rad)), \(fmt(thick)));")
                case "disc":
                    bodyLines.append("float \(varName) = mvfx_shape_disc(in.uv, \(fmt(rad)));")
                case "diamond":
                    bodyLines.append("float \(varName) = mvfx_shape_diamond(in.uv, \(fmt(rad)));")
                default: // "glow"
                    bodyLines.append("float \(varName) = mvfx_shape_glow(in.uv, \(fmt(rad)), \(fmt(thick)));")
                }
                floatNodes.insert(node.id)

            case "fresnel":
                let p = max(node.power ?? 1.5, 0.1)
                bodyLines.append("float \(varName) = pow(clamp(1.0 - abs(dot(normalize(in.worldNormal), normalize(in.viewDir))), 0.0, 1.0), \(fmt(p)));")
                floatNodes.insert(node.id)

            case "mask":
                let axisExpr = ((node.axis ?? "v").lowercased() == "u") ? "in.uv.x" : "in.uv.y"
                let s = node.start ?? 0.0
                let e = node.end ?? 1.0
                let fs = max(node.feather_start ?? 0.1, 0.001)
                let fe = max(node.feather_end ?? 0.1, 0.001)
                bodyLines.append("float \(varName) = smoothstep(\(fmt(s)), \(fmt(s + fs)), \(axisExpr)) * (1.0 - smoothstep(\(fmt(e - fe)), \(fmt(e)), \(axisExpr)));")
                floatNodes.insert(node.id)

            case "noise":
                let sx = (node.scale?.count ?? 0) > 0 ? node.scale![0] : 4.0
                let sy = (node.scale?.count ?? 0) > 1 ? node.scale![1] : sx
                let vx = (node.speed?.count ?? 0) > 0 ? node.speed![0] : 0.0
                let vy = (node.speed?.count ?? 0) > 1 ? node.speed![1] : 0.0
                let oct = max(1, min(node.octaves ?? 2, 4))
                let seed = node.seed ?? 1.0
                bodyLines.append("float \(varName) = mvfx_fbm(in.uv * float2(\(fmt(sx)), \(fmt(sy))) + float2(\(fmt(vx)), \(fmt(vy))) * u.cameraPosAndTime.w + float2(\(fmt(seed * 13.7)), \(fmt(seed * 7.3))), \(oct));")
                floatNodes.insert(node.id)

            case "math":
                let a = resolveFloatArg(node.a, fallback: 0.0)
                let b = resolveFloatArg(node.b, fallback: 1.0)
                let expr: String
                switch (node.fn ?? "multiply").lowercased() {
                case "add": expr = "(\(a) + \(b))"
                case "subtract": expr = "(\(a) - \(b))"
                case "max": expr = "max(\(a), \(b))"
                case "min": expr = "min(\(a), \(b))"
                case "power": expr = "pow(max(\(a), 0.0), \(b))"
                default: expr = "(\(a) * \(b))"
                }
                bodyLines.append("float \(varName) = \(expr);")
                floatNodes.insert(node.id)

            case "remap":
                let inp = resolveFloatName(node.`in`, fallback: 0.5)
                let f0 = (node.from?.count ?? 0) > 0 ? node.from![0] : 0.0
                let f1 = (node.from?.count ?? 0) > 1 ? node.from![1] : 1.0
                let t0 = (node.to?.count ?? 0) > 0 ? node.to![0] : 0.0
                let t1 = (node.to?.count ?? 0) > 1 ? node.to![1] : 1.0
                let p = max(node.power ?? 1.0, 0.05)
                let denom = (abs(f1 - f0) > 1e-5) ? (f1 - f0) : 1.0
                bodyLines.append("float \(varName) = mix(\(fmt(t0)), \(fmt(t1)), pow(clamp((\(inp) - \(fmt(f0))) / \(fmt(denom)), 0.0, 1.0), \(fmt(p))));")
                floatNodes.insert(node.id)

            case "erode":
                let inp = resolveFloatName(node.`in`, fallback: 0.5)
                let soft = max(node.softness ?? 0.15, 0.005)
                if let amt = node.amount {
                    erodeCurve = amt
                    bodyLines.append("float \(varName) = smoothstep(u.params.w - \(fmt(soft)), u.params.w + \(fmt(soft)), \(inp));")
                } else {
                    bodyLines.append("float \(varName) = smoothstep(0.2 - \(fmt(soft)), 0.2 + \(fmt(soft)), \(inp));")
                }
                floatNodes.insert(node.id)

            case "gradient_map":
                let inp = resolveFloatName(node.`in`, fallback: 0.5)
                let stops = node.gradient ?? []
                if stops.isEmpty {
                    bodyLines.append("float3 \(varName) = float3(1.0);")
                } else if stops.count == 1 {
                    let c = ManekiPaletteResolver.resolveColor(stops[0].color, palette: palette)
                    bodyLines.append("float3 \(varName) = \(fmt3(c));")
                } else {
                    let sorted = stops.sorted { $0.t < $1.t }
                    let c0 = ManekiPaletteResolver.resolveColor(sorted[0].color, palette: palette)
                    bodyLines.append("float3 \(varName) = \(fmt3(c0));")
                    for i in 0..<(sorted.count - 1) {
                        let a = sorted[i]
                        let b = sorted[i + 1]
                        let cb = ManekiPaletteResolver.resolveColor(b.color, palette: palette)
                        let span = max(b.t - a.t, 1e-4)
                        bodyLines.append("\(varName) = mix(\(varName), \(fmt3(cb)), clamp((\(inp) - \(fmt(a.t))) / \(fmt(span)), 0.0, 1.0));")
                    }
                }
                vec3Nodes.insert(node.id)

            default:
                bodyLines.append("float \(varName) = 1.0;")
                floatNodes.insert(node.id)
            }
        }

        // Resolve final color expression
        let colorExpr: String
        if let cRef = spec?.color {
            if vec3Nodes.contains(cRef) {
                colorExpr = safeID(cRef)
            } else if floatNodes.contains(cRef) {
                colorExpr = "float3(\(safeID(cRef)))"
            } else {
                colorExpr = fmt3(ManekiPaletteResolver.resolveColor(cRef, palette: palette))
            }
        } else {
            colorExpr = "float3(1.0)"
        }

        // Resolve final alpha expression
        let alphaExpr = resolveFloatArg(spec?.alpha, fallback: 1.0)

        let msl = """
        #include <metal_stdlib>
        using namespace metal;

        struct MeshVertexIn {
            float3 position [[attribute(0)]];
            float3 normal   [[attribute(1)]];
            float2 uv       [[attribute(2)]];
        };

        struct MeshUniforms {
            float4x4 modelMatrix;
            float4x4 viewProjMatrix;
            float4 cameraPosAndTime;
            float4 params;      // x=life, y=opacity, z=emission, w=erodeAmount
            float4 flags;       // x=is2D
        };

        struct MeshVOut {
            float4 pos [[position]];
            float2 uv;
            float3 worldNormal;
            float3 viewDir;
        };

        static inline float mvfx_hash21(float2 p) {
            p = fract(p * float2(123.34, 456.21));
            p += dot(p, p + 45.32);
            return fract(p.x * p.y);
        }

        static inline float mvfx_noise2(float2 p) {
            float2 i = floor(p);
            float2 f = fract(p);
            f = f * f * (3.0 - 2.0 * f);
            float a = mvfx_hash21(i);
            float b = mvfx_hash21(i + float2(1.0, 0.0));
            float c = mvfx_hash21(i + float2(0.0, 1.0));
            float d = mvfx_hash21(i + float2(1.0, 1.0));
            return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
        }

        static inline float mvfx_fbm(float2 p, int octaves) {
            float sum = 0.0;
            float amp = 0.5;
            float norm = 0.0;
            for (int i = 0; i < octaves; ++i) {
                sum += mvfx_noise2(p) * amp;
                norm += amp;
                p = p * 2.03 + float2(17.1, 31.7);
                amp *= 0.5;
            }
            return sum / max(norm, 1e-4);
        }

        static inline float mvfx_shape_glow(float2 uv, float radius, float thickness) {
            float d = length((uv - 0.5) * 2.0) / max(radius, 0.05);
            float falloff = exp(-d * d * (2.6 / max(thickness, 0.05)));
            return clamp(falloff * smoothstep(1.05, 0.45, d), 0.0, 1.0);
        }

        static inline float mvfx_shape_disc(float2 uv, float radius) {
            float d = length((uv - 0.5) * 2.0) / max(radius, 0.05);
            return smoothstep(1.0, 0.82, d);
        }

        static inline float mvfx_shape_ring(float2 uv, float radius, float thickness) {
            float d = length((uv - 0.5) * 2.0);
            return exp(-pow((d - radius) / max(thickness, 0.02), 2.0));
        }

        static inline float mvfx_shape_diamond(float2 uv, float radius) {
            float2 q = abs((uv - 0.5) * 2.0) / max(radius, 0.05);
            return smoothstep(1.0, 0.45, q.x + q.y);
        }

        static inline float mvfx_shape_star(float2 uv, float points, float radius, float thickness) {
            float2 p = (uv - 0.5) * 2.0 / max(radius, 0.05);
            float r = length(p);
            float ang = atan2(p.y, p.x);
            float sector = abs(sin(ang * points * 0.5));
            float spike = smoothstep(thickness, 0.0, sector * r) * smoothstep(1.05, 0.08, r);
            float core = exp(-r * r * 10.0);
            return clamp(max(spike, core), 0.0, 1.0);
        }

        vertex MeshVOut mvfx_mesh_vs(
            const device packed_float3* positions [[buffer(0)]],
            const device packed_float3* normals [[buffer(1)]],
            const device packed_float2* uvs [[buffer(2)]],
            constant MeshUniforms& u [[buffer(3)]],
            uint vid [[vertex_id]]
        ) {
            MeshVOut out;
            float4 localPos = float4(float3(positions[vid]), 1.0);
            if (u.flags.x > 0.5) {
                float4 clipPos = u.modelMatrix * localPos;
                out.pos = clipPos;
                out.worldNormal = float3(0, 0, 1);
                out.viewDir = float3(0, 0, 1);
            } else {
                float4 worldPos = u.modelMatrix * localPos;
                out.pos = u.viewProjMatrix * worldPos;
                float3x3 nMat = float3x3(u.modelMatrix[0].xyz, u.modelMatrix[1].xyz, u.modelMatrix[2].xyz);
                out.worldNormal = normalize(nMat * float3(normals[vid]));
                out.viewDir = normalize(u.cameraPosAndTime.xyz - worldPos.xyz);
            }
            out.uv = float2(uvs[vid]);
            return out;
        }

        fragment float4 mvfx_mesh_fs(
            MeshVOut in [[stage_in]],
            constant MeshUniforms& u [[buffer(0)]]
        ) {
            \(bodyLines.joined(separator: "\n            "))
            float3 col = \(colorExpr) * u.params.z;
            float a = clamp((\(alphaExpr)) * u.params.y, 0.0, 1.0);
            if (a < 0.002) { discard_fragment(); }
            return float4(col * a, a);
        }
        """

        return (msl, erodeCurve)
    }

    // MARK: - Analytical Formula-of-Time Particle Shader (3D + 2D)

    private static let particleMSLSource = """
    #include <metal_stdlib>
    using namespace metal;

    struct ParticleInstance {
        float4 centerAndSize;    // xyz = world/screen pos, w = size
        float4 colorAndAlpha;    // rgb = hdr color, a = alpha
        float4 shapeParams;      // x = aspect, y = spinRad, z = tumbleCos, w = shapeCode (0=dot,1=disc,2=spark,3=diamond,4=star)
        float4 axisAndShade;     // xyz = camera right or velocity dir, w = shadeDarken
    };

    struct ParticleUniforms {
        float4x4 viewProjMatrix;
        float4 camRightAndIs2D;
        float4 camUpAndPad;
        float4 viewportSizeAndPad;
    };

    struct PVOut {
        float4 pos [[position]];
        float2 uv;
        float4 color;
        float shapeCode;
        float shadeFactor;
    };

    vertex PVOut mvfx_particle_vs(
        const device ParticleInstance* instances [[buffer(0)]],
        constant ParticleUniforms& u [[buffer(1)]],
        uint vid [[vertex_id]],
        uint iid [[instance_id]]
    ) {
        const float2 corners[4] = {
            float2(-1.0, -1.0),
            float2( 1.0, -1.0),
            float2(-1.0,  1.0),
            float2( 1.0,  1.0)
        };
        float2 c = corners[vid];
        ParticleInstance inst = instances[iid];

        float sz = inst.centerAndSize.w;
        float aspect = max(inst.shapeParams.x, 0.15);
        float spin = inst.shapeParams.y;
        float tumble = inst.shapeParams.z;

        float2 q = float2(c.x * aspect, c.y * max(abs(tumble), 0.18));
        float cs = cos(spin), sn = sin(spin);
        float2 r = float2(q.x * cs - q.y * sn, q.x * sn + q.y * cs);

        PVOut out;
        if (u.camRightAndIs2D.w > 0.5) {
            float2 px = inst.centerAndSize.xy + r * sz;
            float2 ndc = float2(
                (px.x / max(u.viewportSizeAndPad.x, 1.0)) * 2.0 - 1.0,
                1.0 - (px.y / max(u.viewportSizeAndPad.y, 1.0)) * 2.0
            );
            out.pos = float4(ndc, 0.0, 1.0);
        } else {
            float3 worldPos = inst.centerAndSize.xyz
                + u.camRightAndIs2D.xyz * (r.x * sz)
                + u.camUpAndPad.xyz * (r.y * sz);
            out.pos = u.viewProjMatrix * float4(worldPos, 1.0);
        }

        out.uv = c * 0.5 + 0.5;
        out.color = inst.colorAndAlpha;
        out.shapeCode = inst.shapeParams.w;
        out.shadeFactor = mix(1.0 - inst.axisAndShade.w, 1.0, abs(tumble));
        return out;
    }

    fragment float4 mvfx_particle_fs(PVOut in [[stage_in]]) {
        float2 p = (in.uv - 0.5) * 2.0;
        float r = length(p);
        float mask = 0.0;
        int code = int(in.shapeCode + 0.5);
        if (code == 1) {
            // Crisp petal / disc silhouette
            mask = smoothstep(1.0, 0.72, r);
        } else if (code == 2) {
            // Sharp elongated spark streak
            float2 q = float2(p.x * 0.65, p.y * 2.2);
            mask = exp(-dot(q, q) * 3.8) * smoothstep(1.0, 0.2, r);
        } else if (code == 3) {
            // 4-point anime diamond sparkle
            float d = abs(p.x) + abs(p.y);
            float crossSpike = exp(-abs(p.x) * 8.0 - abs(p.y) * 2.2) + exp(-abs(p.y) * 8.0 - abs(p.x) * 2.2);
            mask = clamp(max(smoothstep(1.0, 0.35, d), crossSpike * 0.85), 0.0, 1.0);
        } else if (code == 4) {
            float ang = atan2(p.y, p.x);
            float spike = smoothstep(0.18, 0.0, abs(sin(ang * 2.0)) * r) * smoothstep(1.0, 0.1, r);
            mask = clamp(max(spike, exp(-r * r * 8.0)), 0.0, 1.0);
        } else {
            // Soft luminous dust mote / glint dot
            mask = exp(-r * r * 3.4) * smoothstep(1.0, 0.3, r);
        }

        float a = clamp(in.color.a * mask, 0.0, 1.0);
        if (a < 0.002) { discard_fragment(); }
        float3 col = in.color.rgb * in.shadeFactor;
        return float4(col * a, a);
    }
    """

    // MARK: - Pipeline Builder

    private func makePipeline(
        vs: MTLFunction,
        fs: MTLFunction,
        sampleCount: Int,
        isMixBlend: Bool
    ) throws -> MTLRenderPipelineState {
        let d = MTLRenderPipelineDescriptor()
        d.vertexFunction = vs
        d.fragmentFunction = fs
        d.rasterSampleCount = sampleCount
        d.depthAttachmentPixelFormat = depthFormat

        let att = d.colorAttachments[0]!
        att.pixelFormat = colorFormat
        att.isBlendingEnabled = true
        att.rgbBlendOperation = .add
        att.alphaBlendOperation = .add
        if isMixBlend {
            // Premultiplied alpha-over blending (petals cover naturally without glowing)
            att.sourceRGBBlendFactor = .one
            att.destinationRGBBlendFactor = .oneMinusSourceAlpha
            att.sourceAlphaBlendFactor = .one
            att.destinationAlphaBlendFactor = .oneMinusSourceAlpha
        } else {
            // Premultiplied additive glow (sparks, dust motes, sunbeams, magic auras)
            att.sourceRGBBlendFactor = .one
            att.destinationRGBBlendFactor = .one
            att.sourceAlphaBlendFactor = .one
            att.destinationAlphaBlendFactor = .oneMinusSourceAlpha
        }
        return try device.makeRenderPipelineState(descriptor: d)
    }

    private func fmt(_ v: Float) -> String {
        String(format: "%.5f", v)
    }

    private func fmt3(_ v: SIMD3<Float>) -> String {
        String(format: "float3(%.5f, %.5f, %.5f)", v.x, v.y, v.z)
    }
}
