import Foundation
import simd

/// Decodable subset of the open MIT `maneki-vfx/0` JSON specification (`francosae/maneki-vfx`),
/// allowing AlicePet to load real `.vfx.json` files and LLM-generated effects natively in Swift + Metal.
struct ManekiVFXDocument: Decodable {
    let format: String?
    let name: String
    let space: String?          // "2d" or "3d"
    let duration: Float?
    let loop: Bool?
    let palette: [String: String]?
    let layers: [ManekiLayerSpec]

    var is3D: Bool { (space ?? "3d").lowercased() == "3d" }
    var resolvedDuration: Float { max(duration ?? 2.0, 0.1) }
    var isLooping: Bool { loop ?? false }
}

struct ManekiLayerSpec: Decodable {
    let id: String
    let type: String            // "sprite", "mesh_shell", "burst"
    let role: String?
    let start: Float?
    let life: Float?
    let blend: String?          // "add" (default) or "mix"
    let billboard: Bool?
    let plane: String?          // "xz" / "xy"
    let position: [Float]?
    let size: ManekiSizeValue?
    let scale: ManekiScaleCurve?
    let opacity: ManekiCurve?
    let mesh: ManekiMeshSpec?
    let material: ManekiMaterialSpec?

    // Burst / analytical formula-of-time particle parameters
    let count: Int?
    let rate: Float?
    let prewarm: Bool?
    let seed: Int?
    let emit_shape: String?     // "volume", "box", "sphere", "ring", "point"
    let emit_size: [Float]?
    let volume_fade: Float?
    let direction: [Float]?
    let spread: Float?
    let speed: ManekiRange?
    let drag: Float?
    let gravity: Float?
    let turbulence: Float?
    let sway: Float?
    let sway_rate: ManekiRange?
    let orbit: ManekiRange?
    let attract: Float?
    let attract_to: [Float]?
    let orient: String?         // "tumble", "velocity", "billboard"
    let spin: ManekiRange?
    let shade: Float?
    let lifetime: ManekiRange?
    let aspect: ManekiRange?
    let size_over_life: [[Float]]?
    let alpha_over_life: [[Float]]?
    let flicker: Float?
    let shape: String?          // "dot", "spark", "diamond", "star", "disc"
    let color: ManekiColorValue?
    let color_random: ManekiColorValue?
    let emission: ManekiCurve?

    var startTime: Float { start ?? 0.0 }
    var positionVec: SIMD3<Float> {
        let p = position ?? [0, 0, 0]
        return SIMD3<Float>(
            p.count > 0 ? p[0] : 0,
            p.count > 1 ? p[1] : 0,
            p.count > 2 ? p[2] : 0
        )
    }
    var directionVec: SIMD3<Float> {
        let d = direction ?? [0, 1, 0]
        let v = SIMD3<Float>(
            d.count > 0 ? d[0] : 0,
            d.count > 1 ? d[1] : 1,
            d.count > 2 ? d[2] : 0
        )
        let len = simd_length(v)
        return len > 1e-4 ? (v / len) : SIMD3<Float>(0, 1, 0)
    }
    var emitSizeVec: SIMD3<Float> {
        let s = emit_size ?? [0, 0, 0]
        return SIMD3<Float>(
            s.count > 0 ? s[0] : 0,
            s.count > 1 ? s[1] : 0,
            s.count > 2 ? s[2] : 0
        )
    }
    var isMixBlend: Bool { (blend ?? "add").lowercased() == "mix" }
}

struct ManekiMeshSpec: Decodable {
    let shape: String           // "cylinder", "ring", "disc", "quad"
    let radius: Float?
    let radius_bottom: Float?
    let radius_top: Float?
    let inner: Float?
    let outer: Float?
    let height: Float?
    let segments: Int?
}

struct ManekiMaterialSpec: Decodable {
    let nodes: [ManekiShaderNode]?
    let color: String?
    let alpha: ManekiScalarOrNode?
    let emission: ManekiCurve?
}

struct ManekiShaderNode: Decodable {
    let id: String
    let op: String              // "shape", "fresnel", "mask", "noise", "math", "remap", "erode", "gradient_map"
    let shape: String?          // "glow", "star", "ring", "disc", "diamond"
    let fn: String?             // "multiply", "add", "subtract", "max", "min", "power"
    let a: ManekiScalarOrNode?
    let b: ManekiScalarOrNode?
    let `in`: String?
    let axis: String?           // "u", "v"
    let start: Float?
    let end: Float?
    let feather_start: Float?
    let feather_end: Float?
    let points: Float?
    let radius: Float?
    let thickness: Float?
    let power: Float?
    let from: [Float]?
    let to: [Float]?
    let scale: [Float]?
    let speed: [Float]?
    let octaves: Int?
    let seed: Float?
    let amount: ManekiCurve?
    let softness: Float?
    let gradient: [ManekiGradientStop]?
}

struct ManekiGradientStop: Decodable {
    let t: Float
    let color: String

    init(from decoder: Decoder) throws {
        var arr = try decoder.unkeyedContainer()
        t = try arr.decode(Float.self)
        color = try arr.decode(String.self)
    }
}

enum ManekiScalarOrNode: Decodable {
    case scalar(Float)
    case node(String)

    init(from decoder: Decoder) throws {
        let c = try decoder.singleValueContainer()
        if let f = try? c.decode(Float.self) {
            self = .scalar(f)
        } else {
            self = .node(try c.decode(String.self))
        }
    }
}

struct ManekiRange: Decodable {
    let minVal: Float
    let maxVal: Float

    init(minVal: Float, maxVal: Float) {
        self.minVal = minVal
        self.maxVal = maxVal
    }

    init(from decoder: Decoder) throws {
        if let arr = try? decoder.singleValueContainer().decode([Float].self), !arr.isEmpty {
            minVal = arr[0]
            maxVal = arr.count > 1 ? arr[1] : arr[0]
        } else {
            let v = try decoder.singleValueContainer().decode(Float.self)
            minVal = v
            maxVal = v
        }
    }
}

/// Decodes either a fixed scalar, `[min, max]` range, or a `{"curve": ...}` size spec.
struct ManekiSizeValue: Decodable {
    let minVal: Float
    let maxVal: Float
    let curve: ManekiCurve?

    init(from decoder: Decoder) throws {
        if let curveObj = try? ManekiCurve(from: decoder), !curveObj.keys.isEmpty {
            self.curve = curveObj
            self.minVal = curveObj.evaluate(at: 0)
            self.maxVal = curveObj.evaluate(at: 0)
        } else if let arr = try? decoder.singleValueContainer().decode([Float].self), !arr.isEmpty {
            self.curve = nil
            self.minVal = arr[0]
            self.maxVal = arr.count > 1 ? arr[1] : arr[0]
        } else {
            let v = (try? decoder.singleValueContainer().decode(Float.self)) ?? 1.0
            self.curve = nil
            self.minVal = v
            self.maxVal = v
        }
    }

    func evaluateScalar(at lifeT: Float) -> Float {
        if let curve { return curve.evaluate(at: lifeT) }
        return minVal
    }

    func evaluateXY(at lifeT: Float) -> SIMD2<Float> {
        if let curve {
            let s = curve.evaluate(at: lifeT)
            return SIMD2<Float>(s, s)
        }
        return SIMD2<Float>(minVal, maxVal)
    }
}

struct ManekiCurveKey: Decodable {
    let t: Float
    let value: Float

    init(t: Float, value: Float) {
        self.t = t
        self.value = value
    }

    init(from decoder: Decoder) throws {
        var c = try decoder.unkeyedContainer()
        t = try c.decode(Float.self)
        value = try c.decode(Float.self)
        // Optional per-key ease string is ignored gracefully if present
        _ = try? c.decode(String.self)
    }
}

struct ManekiCurve: Decodable {
    let keys: [ManekiCurveKey]
    let ease: String?

    init(constant: Float) {
        self.keys = [ManekiCurveKey(t: 0, value: constant)]
        self.ease = nil
    }

    private enum CodingKeys: String, CodingKey {
        case curve, ease
    }

    init(from decoder: Decoder) throws {
        if let f = try? decoder.singleValueContainer().decode(Float.self) {
            self.keys = [ManekiCurveKey(t: 0, value: f)]
            self.ease = nil
            return
        }
        if let rawKeys = try? decoder.singleValueContainer().decode([ManekiCurveKey].self) {
            self.keys = rawKeys
            self.ease = nil
            return
        }
        let obj = try decoder.container(keyedBy: CodingKeys.self)
        self.keys = (try? obj.decode([ManekiCurveKey].self, forKey: .curve)) ?? []
        self.ease = try? obj.decode(String.self, forKey: .ease)
    }

    func evaluate(at u: Float) -> Float {
        guard !keys.isEmpty else { return 1.0 }
        if keys.count == 1 { return keys[0].value }
        let t = min(max(u, 0.0), 1.0)
        if t <= keys[0].t { return keys[0].value }
        for i in 0..<(keys.count - 1) {
            let a = keys[i]
            let b = keys[i + 1]
            if t <= b.t {
                let raw = (t - a.t) / max(b.t - a.t, 1e-5)
                let f = Self.applyEase(raw, name: ease)
                return a.value + (b.value - a.value) * f
            }
        }
        return keys[keys.count - 1].value
    }

    static func applyEase(_ x: Float, name: String?) -> Float {
        let t = min(max(x, 0), 1)
        switch (name ?? "").lowercased() {
        case "out": return 1.0 - (1.0 - t) * (1.0 - t)
        case "in": return t * t
        case "in_out": return t * t * (3.0 - 2.0 * t)
        case "expo_out": return t >= 1.0 ? 1.0 : 1.0 - pow(2.0, -10.0 * t)
        default: return t
        }
    }
}

/// Decodes scalar or 3D vector scale curve (`[0, 0.25]` or `[0, [1, 0.25, 1]]`).
struct ManekiScaleCurve: Decodable {
    struct Key: Decodable {
        let t: Float
        let v: SIMD3<Float>

        init(from decoder: Decoder) throws {
            var c = try decoder.unkeyedContainer()
            t = try c.decode(Float.self)
            if let arr = try? c.decode([Float].self), arr.count >= 3 {
                v = SIMD3<Float>(arr[0], arr[1], arr[2])
            } else {
                let s = try c.decode(Float.self)
                v = SIMD3<Float>(repeating: s)
            }
            _ = try? c.decode(String.self)
        }
    }

    let keys: [Key]
    let ease: String?

    private enum CodingKeys: String, CodingKey { case curve, ease }

    init(from decoder: Decoder) throws {
        if let f = try? decoder.singleValueContainer().decode(Float.self) {
            self.keys = []
            self.ease = nil
            _ = f
            return
        }
        let obj = try decoder.container(keyedBy: CodingKeys.self)
        self.keys = (try? obj.decode([Key].self, forKey: .curve)) ?? []
        self.ease = try? obj.decode(String.self, forKey: .ease)
    }

    func evaluate(at u: Float) -> SIMD3<Float> {
        guard !keys.isEmpty else { return SIMD3<Float>(repeating: 1.0) }
        if keys.count == 1 { return keys[0].v }
        let t = min(max(u, 0), 1)
        if t <= keys[0].t { return keys[0].v }
        for i in 0..<(keys.count - 1) {
            let a = keys[i]
            let b = keys[i + 1]
            if t <= b.t {
                let raw = (t - a.t) / max(b.t - a.t, 1e-5)
                let f = ManekiCurve.applyEase(raw, name: ease)
                return simd_mix(a.v, b.v, SIMD3<Float>(repeating: f))
            }
        }
        return keys[keys.count - 1].v
    }
}

struct ManekiColorValue: Decodable {
    let stops: [(t: Float, color: String)]

    init(from decoder: Decoder) throws {
        if let str = try? decoder.singleValueContainer().decode(String.self) {
            self.stops = [(0.0, str)]
            return
        }
        if let arr = try? decoder.singleValueContainer().decode([ManekiGradientStop].self), !arr.isEmpty {
            self.stops = arr.map { ($0.t, $0.color) }
            return
        }
        self.stops = [(0.0, "#ffffff")]
    }
}

enum ManekiPaletteResolver {
    static func resolveColor(_ token: String, palette: [String: String]) -> SIMD3<Float> {
        var hex = token.trimmingCharacters(in: .whitespacesAndNewlines)
        if hex.hasPrefix("$") {
            let key = String(hex.dropFirst())
            hex = palette[key] ?? "#ffffff"
        }
        if hex.hasPrefix("#") {
            hex = String(hex.dropFirst())
        }
        guard hex.count >= 6, let val = UInt32(hex.prefix(6), radix: 16) else {
            return SIMD3<Float>(1, 1, 1)
        }
        let r = Float((val >> 16) & 0xFF) / 255.0
        let g = Float((val >> 8) & 0xFF) / 255.0
        let b = Float(val & 0xFF) / 255.0
        return SIMD3<Float>(r, g, b)
    }

    static func sampleGradient(_ stops: [(t: Float, color: String)], at u: Float, palette: [String: String]) -> SIMD3<Float> {
        guard !stops.isEmpty else { return SIMD3<Float>(1, 1, 1) }
        if stops.count == 1 { return resolveColor(stops[0].color, palette: palette) }
        let t = min(max(u, 0), 1)
        if t <= stops[0].t { return resolveColor(stops[0].color, palette: palette) }
        for i in 0..<(stops.count - 1) {
            let a = stops[i]
            let b = stops[i + 1]
            if t <= b.t {
                let f = (t - a.t) / max(b.t - a.t, 1e-5)
                return simd_mix(
                    resolveColor(a.color, palette: palette),
                    resolveColor(b.color, palette: palette),
                    SIMD3<Float>(repeating: f)
                )
            }
        }
        return resolveColor(stops[stops.count - 1].color, palette: palette)
    }
}
