import Foundation

extension PhotographyPostProcessor {
    static let metalSource = """
    #include <metal_stdlib>
    using namespace metal;

    struct PPVertexOut {
        float4 pos [[position]];
        float2 uv;
    };

    struct BloomUniforms {
        float2 texelSize;
        float threshold;
        float isFirstPass;
    };

    struct CompositeUniforms {
        float bloomIntensity;
        float bloomThreshold;
        float depthRimStrength;
        float lightWrapStrength;
        float dofStrength;
        float warmGoldStreakStrength;
        float lowAngleFlareStrength;
        float grainStrength;
        float vignetteStrength;
        float warmth;
        float agxBlend;
        float hasLUT;
        float nearZ;
        float farZ;
        float focusDepth;
        float closeUpFactor;
        float lowAngleFactor;
        float hasOpaqueBg;
        float elapsedTime;
        float _pad0;
        float2 keyLightDir2D;
        float2 texelSize;
        float4 modelAuraColorAndStrength;
    };

    vertex PPVertexOut pp_fullscreen_vs(uint vid [[vertex_id]]) {
        float2 positions[3] = {
            float2(-1.0, -1.0),
            float2( 3.0, -1.0),
            float2(-1.0,  3.0)
        };
        float2 uvs[3] = {
            float2(0.0, 1.0),
            float2(2.0, 1.0),
            float2(0.0, -1.0)
        };
        PPVertexOut out;
        out.pos = float4(positions[vid], 0.0, 1.0);
        out.uv = uvs[vid];
        return out;
    }

    fragment float pp_resolve_depth_msaa_fs(
        PPVertexOut in [[stage_in]],
        depth2d_ms<float, access::read> depthTex [[texture(0)]]
    ) {
        uint2 coord = uint2(in.pos.xy);
        uint count = depthTex.get_num_samples();
        float dMin = 1.0;
        for (uint s = 0; s < count; ++s) {
            dMin = min(dMin, depthTex.read(coord, s));
        }
        return dMin;
    }

    fragment float pp_resolve_depth_single_fs(
        PPVertexOut in [[stage_in]],
        depth2d<float, access::read> depthTex [[texture(0)]]
    ) {
        return depthTex.read(uint2(in.pos.xy));
    }

    static inline float luma(float3 c) {
        return dot(c, float3(0.2126, 0.7152, 0.0722));
    }

    fragment float4 pp_bloom_down_fs(
        PPVertexOut in [[stage_in]],
        texture2d<float> srcTex [[texture(0)]],
        sampler linSamp [[sampler(0)]],
        constant BloomUniforms& u [[buffer(0)]]
    ) {
        float2 d = u.texelSize;
        float4 c0 = srcTex.sample(linSamp, in.uv);
        float4 c1 = srcTex.sample(linSamp, in.uv + float2(-d.x, -d.y));
        float4 c2 = srcTex.sample(linSamp, in.uv + float2( d.x, -d.y));
        float4 c3 = srcTex.sample(linSamp, in.uv + float2(-d.x,  d.y));
        float4 c4 = srcTex.sample(linSamp, in.uv + float2( d.x,  d.y));
        float4 avg = c0 * 0.4 + (c1 + c2 + c3 + c4) * 0.15;

        if (u.isFirstPass > 0.5) {
            // Soft knee bright-pass preserving anime pastel luminance
            float br = luma(avg.rgb);
            float knee = 0.25;
            float soft = clamp(br - u.threshold + knee, 0.0, 2.0 * knee);
            soft = (soft * soft) / (4.0 * knee + 1e-4);
            float contrib = max(br - u.threshold, soft) / max(br, 1e-4);
            return float4(avg.rgb * contrib, avg.a);
        }
        return avg;
    }

    fragment float4 pp_bloom_up_fs(
        PPVertexOut in [[stage_in]],
        texture2d<float> srcTex [[texture(0)]],
        sampler linSamp [[sampler(0)]],
        constant BloomUniforms& u [[buffer(0)]]
    ) {
        float2 d = u.texelSize * 1.5;
        float4 sum = srcTex.sample(linSamp, in.uv + float2(-d.x * 2.0, 0.0)) * (1.0 / 12.0);
        sum += srcTex.sample(linSamp, in.uv + float2( d.x * 2.0, 0.0)) * (1.0 / 12.0);
        sum += srcTex.sample(linSamp, in.uv + float2(0.0, -d.y * 2.0)) * (1.0 / 12.0);
        sum += srcTex.sample(linSamp, in.uv + float2(0.0,  d.y * 2.0)) * (1.0 / 12.0);
        sum += srcTex.sample(linSamp, in.uv + float2(-d.x, -d.y)) * (2.0 / 12.0);
        sum += srcTex.sample(linSamp, in.uv + float2( d.x, -d.y)) * (2.0 / 12.0);
        sum += srcTex.sample(linSamp, in.uv + float2(-d.x,  d.y)) * (2.0 / 12.0);
        sum += srcTex.sample(linSamp, in.uv + float2( d.x,  d.y)) * (2.0 / 12.0);
        return sum;
    }

    static inline float linearizeDepth(float ndcD, float nearZ, float farZ) {
        return (nearZ * farZ) / max(farZ - ndcD * (farZ - nearZ), 1e-4);
    }

    // Compact AgX-inspired tone mapper keeping anime hair/skin saturated without yellowing highlights
    static inline float3 agxToneMap(float3 col) {
        const float3x3 agxMat = float3x3(
            float3(0.84247906, 0.04232824, 0.04237565),
            float3(0.07843360, 0.87846864, 0.07843360),
            float3(0.07922375, 0.07916613, 0.87914297)
        );
        const float3x3 agxInv = float3x3(
            float3( 1.19687900, -0.05289685, -0.05297163),
            float3(-0.09802088,  1.15190313, -0.09804345),
            float3(-0.09902974, -0.09896118,  1.15107367)
        );
        float3 v = max(agxMat * col, float3(1e-5));
        // Gentle S-curve contrast preserving luminous pastel highlights
        v = (v * (2.25 * v + 0.14)) / (v * (2.15 * v + 0.56) + 0.055);
        return clamp(agxInv * v, 0.0, 1.0);
    }

    static inline float hash12(float2 p) {
        float3 p3 = fract(float3(p.xyx) * 0.1031);
        p3 += dot(p3, p3.yzx + 33.33);
        return fract((p3.x + p3.y) * p3.z);
    }

    fragment float4 pp_composite_fs(
        PPVertexOut in [[stage_in]],
        texture2d<float> colorTex [[texture(0)]],
        texture2d<float> depthTex [[texture(1)]],
        texture2d<float> sceneDepthTex [[texture(2)]],
        texture2d<float> bloomTex [[texture(3)]],
        texture3d<float> lutTex [[texture(4)]],
        sampler linSamp [[sampler(0)]],
        sampler nearSamp [[sampler(1)]],
        constant CompositeUniforms& u [[buffer(0)]]
    ) {
        float4 baseSample = colorTex.sample(linSamp, in.uv);
        float alpha = baseSample.a;

        // Mode 1 transparent window: keep pure background pixels clean and transparent
        if (u.hasOpaqueBg < 0.5 && alpha < 0.002) {
            return float4(0.0);
        }

        // Unpremultiply safely for Mode 1 transparent edges so color grading never darkens fringes
        float3 rgb = (u.hasOpaqueBg < 0.5 && alpha > 0.002)
            ? (baseSample.rgb / max(alpha, 0.002))
            : baseSample.rgb;

        float ndcDepth = depthTex.sample(nearSamp, in.uv).r;
        float linZ = linearizeDepth(ndcDepth, u.nearZ, u.farZ);
        float sceneNdcD = sceneDepthTex.sample(nearSamp, in.uv).r;
        bool isCharacter = (u.hasOpaqueBg > 0.5)
            ? (ndcDepth < sceneNdcD - 0.00012 && ndcDepth < 0.9999)
            : (alpha > 0.05);

        // 1. Dynamic Aperture Shallow Depth of Field (stronger as camera zooms closer to face)
        if (u.dofStrength > 0.001 && u.hasOpaqueBg > 0.5) {
            float apertureScale = mix(0.28, 1.0, u.closeUpFactor);
            float distFromFocus = abs(linZ - u.focusDepth);
            // Keep a generous crisp focus slab across the character's face & upper body
            float focusSlab = mix(0.45, 0.24, u.closeUpFactor);
            float coc = smoothstep(focusSlab, focusSlab + 1.8, distFromFocus) * u.dofStrength * apertureScale;

            if (coc > 0.015) {
                float maxRadiusPx = mix(4.5, 11.5, u.closeUpFactor) * coc;
                float2 px = u.texelSize * maxRadiusPx;
                // 10-tap golden-angle Vogel disk bokeh (smooth circular defocus, fast on M1)
                const float2 offsets[10] = {
                    float2( 0.28,  0.00), float2(-0.21,  0.34), float2(-0.18, -0.45),
                    float2( 0.55, -0.11), float2(-0.46,  0.48), float2( 0.08,  0.74),
                    float2( 0.65,  0.52), float2(-0.82, -0.22), float2( 0.34, -0.84),
                    float2(-0.42, -0.81)
                };
                float3 acc = rgb;
                float wSum = 1.0;
                for (int i = 0; i < 10; ++i) {
                    float2 suv = clamp(in.uv + offsets[i] * px, float2(0.001), float2(0.999));
                    float sDepth = linearizeDepth(depthTex.sample(nearSamp, suv).r, u.nearZ, u.farZ);
                    // Prevent crisp in-focus character foreground from bleeding into blurred background
                    float sCoc = smoothstep(focusSlab, focusSlab + 1.8, abs(sDepth - u.focusDepth));
                    float w = (sDepth >= linZ - 0.12) ? 1.0 : sCoc;
                    acc += colorTex.sample(linSamp, suv).rgb * w;
                    wSum += w;
                }
                rgb = acc / max(wSum, 1.0);
            }
        }

        // 2. Screen-space Depth-based Anime Cel Rim Light (uniform-width crisp silhouette highlight)
        if (u.depthRimStrength > 0.001 && isCharacter) {
            float2 rimOffset = u.keyLightDir2D * u.texelSize * 2.2;
            float2 sampleUV = clamp(in.uv + rimOffset, float2(0.001), float2(0.999));
            float neighborDepth = depthTex.sample(nearSamp, sampleUV).r;
            float neighborLinZ = linearizeDepth(neighborDepth, u.nearZ, u.farZ);
            float depthJump = neighborLinZ - linZ;
            float rimMask = smoothstep(0.06, 0.24, depthJump);
            // Warm sunlit cel rim tint
            float3 rimColor = float3(1.00, 0.96, 0.90);
            rgb = mix(rgb, min(rgb + rimColor * 0.42, float3(1.0)), rimMask * u.depthRimStrength);
        }

        // 2b. V1 Model-Coupled Full-Body Silhouette Rim Aura (works identically in Mode 1 & Mode 2, 0 VRMMetalKit edits)
        float auraStrength = u.modelAuraColorAndStrength.w;
        if (auraStrength > 0.001 && isCharacter) {
            float edgeScore = 0.0;
            const float2 dirs[8] = {
                float2( 1.0,  0.0), float2(-1.0,  0.0), float2( 0.0,  1.0), float2( 0.0, -1.0),
                float2( 0.707,  0.707), float2(-0.707,  0.707), float2( 0.707, -0.707), float2(-0.707, -0.707)
            };
            float2 rad1 = u.texelSize * 2.8;
            float2 rad2 = u.texelSize * 6.5;
            for (int i = 0; i < 8; ++i) {
                float2 uv1 = clamp(in.uv + dirs[i] * rad1, float2(0.001), float2(0.999));
                float2 uv2 = clamp(in.uv + dirs[i] * rad2, float2(0.001), float2(0.999));
                if (u.hasOpaqueBg > 0.5) {
                    float d1 = linearizeDepth(depthTex.sample(nearSamp, uv1).r, u.nearZ, u.farZ);
                    float d2 = linearizeDepth(depthTex.sample(nearSamp, uv2).r, u.nearZ, u.farZ);
                    edgeScore += smoothstep(0.05, 0.22, d1 - linZ) * 0.65;
                    edgeScore += smoothstep(0.08, 0.30, d2 - linZ) * 0.35;
                } else {
                    float a1 = colorTex.sample(linSamp, uv1).a;
                    float a2 = colorTex.sample(linSamp, uv2).a;
                    edgeScore += (1.0 - smoothstep(0.15, 0.85, a1)) * 0.65;
                    edgeScore += (1.0 - smoothstep(0.15, 0.85, a2)) * 0.35;
                }
            }
            float rimMask = clamp(edgeScore * 0.42, 0.0, 1.0);
            // Gentle upward-flowing shimmer wave across the silhouette rim
            float wave = 0.78 + 0.22 * sin(in.uv.y * 18.0 - u.elapsedTime * 4.5 + in.uv.x * 5.0);
            float3 auraCol = u.modelAuraColorAndStrength.rgb * (0.85 + 0.35 * rimMask);
            rgb = clamp(rgb + auraCol * rimMask * auraStrength * wave * 0.92, 0.0, 1.0);
        }

        // 3. Light Wrap (AE-style background highlight bleed across character silhouette in Mode 2)
        float3 bloom = bloomTex.sample(linSamp, in.uv).rgb;
        if (u.lightWrapStrength > 0.001 && u.hasOpaqueBg > 0.5 && isCharacter) {
            // Measure proximity to background edge via 4 cardinal depth probes (~3.5px)
            float2 e = u.texelSize * 3.5;
            float edgeBg = 0.0;
            edgeBg += step(sceneDepthTex.sample(nearSamp, clamp(in.uv + float2( e.x, 0.0), 0.0, 1.0)).r - 0.00012,
                           depthTex.sample(nearSamp, clamp(in.uv + float2( e.x, 0.0), 0.0, 1.0)).r);
            edgeBg += step(sceneDepthTex.sample(nearSamp, clamp(in.uv + float2(-e.x, 0.0), 0.0, 1.0)).r - 0.00012,
                           depthTex.sample(nearSamp, clamp(in.uv + float2(-e.x, 0.0), 0.0, 1.0)).r);
            edgeBg += step(sceneDepthTex.sample(nearSamp, clamp(in.uv + float2(0.0,  e.y), 0.0, 1.0)).r - 0.00012,
                           depthTex.sample(nearSamp, clamp(in.uv + float2(0.0,  e.y), 0.0, 1.0)).r);
            edgeBg += step(sceneDepthTex.sample(nearSamp, clamp(in.uv + float2(0.0, -e.y), 0.0, 1.0)).r - 0.00012,
                           depthTex.sample(nearSamp, clamp(in.uv + float2(0.0, -e.y), 0.0, 1.0)).r);
            float wrapMask = clamp(edgeBg * 0.25, 0.0, 1.0);
            // Screen blend blurred bright background onto character rim
            float3 wrapGlow = bloom * u.lightWrapStrength * (0.35 + 0.65 * wrapMask);
            rgb = 1.0 - (1.0 - clamp(rgb, 0.0, 1.0)) * (1.0 - clamp(wrapGlow, 0.0, 0.65));
        }

        // 4. Dual-Kawase Pro-Mist / Anime Soft Diffusion Bloom
        if (u.bloomIntensity > 0.001) {
            float3 mist = bloom * u.bloomIntensity;
            rgb = 1.0 - (1.0 - clamp(rgb, 0.0, 1.0)) * (1.0 - clamp(mist, 0.0, 0.55));
        }

        // 5. Restrained Warm-Gold Neon Anamorphic Streak & Close-Up / Low-Angle Optical Flare
        float opticalTrigger = clamp(u.closeUpFactor * 0.75 + u.lowAngleFactor * 0.90, 0.0, 1.0);
        if (u.warmGoldStreakStrength > 0.001 && opticalTrigger > 0.02) {
            // Tight horizontal sampling of bright highlights -> crisp, refined warm champagne-gold streak
            float streakSpread = mix(0.018, 0.042, opticalTrigger);
            float3 hSum = float3(0.0);
            const float hOff[6] = { -1.0, -0.60, -0.25, 0.25, 0.60, 1.0 };
            const float hW[6]   = { 0.08,  0.16,  0.26, 0.26, 0.16, 0.08 };
            for (int i = 0; i < 6; ++i) {
                float2 suv = clamp(in.uv + float2(hOff[i] * streakSpread, 0.0), float2(0.001), float2(0.999));
                float3 s = bloomTex.sample(linSamp, suv).rgb;
                // Subtle warm-gold core with delicate rose-peach outer wing dispersion
                float3 tint = mix(float3(1.00, 0.85, 0.58), float3(1.00, 0.70, 0.56), abs(hOff[i]));
                hSum += s * tint * hW[i];
            }
            float streakAmt = u.warmGoldStreakStrength * (0.28 + 0.72 * opticalTrigger);
            rgb += hSum * streakAmt * 0.62;
        }

        if (u.lowAngleFlareStrength > 0.001 && opticalTrigger > 0.05) {
            // Delicate upper-corner warm-gold optical light leak + subtle halo ring (never giant/cheap)
            float2 flareOrigin = float2(0.76 - u.lowAngleFactor * 0.14, 0.14 + u.closeUpFactor * 0.06);
            float2 delta = in.uv - flareOrigin;
            float dist = length(delta * float2(1.0, 0.85));

            // Slim diagonal warm-gold ribbon across upper highlight corner
            float ribbonCoord = (delta.x * 0.42 + delta.y * 0.91);
            float ribbon = exp(-abs(ribbonCoord) * 18.0) * exp(-dist * 3.2);
            // Whisper-thin optical lens ghost ring opposite the flare anchor
            float2 ghostOrigin = float2(0.5) - (flareOrigin - float2(0.5)) * 0.45;
            float ghostDist = length((in.uv - ghostOrigin) * float2(1.0, 0.9));
            float ghostRing = exp(-pow((ghostDist - 0.16) * 28.0, 2.0)) * 0.22;

            float3 goldCore = float3(1.00, 0.84, 0.54);
            float3 peachHalo = float3(1.00, 0.72, 0.58);
            float3 flareCol = goldCore * ribbon * 0.48 + peachHalo * ghostRing;
            float mask = (u.hasOpaqueBg > 0.5) ? 1.0 : smoothstep(0.05, 0.45, alpha);
            rgb += flareCol * u.lowAngleFlareStrength * opticalTrigger * mask;
        }

        // 6. Color Harmony: Warmth + AgX Tone Mapping + Optional User 3D .cube LUT
        if (abs(u.warmth) > 0.001) {
            rgb.r *= (1.0 + u.warmth * 0.14);
            rgb.g *= (1.0 + u.warmth * 0.05);
            rgb.b *= (1.0 - u.warmth * 0.10);
        }

        if (u.agxBlend > 0.001) {
            float3 mapped = agxToneMap(max(rgb, float3(0.0)));
            rgb = mix(clamp(rgb, 0.0, 1.0), mapped, u.agxBlend);
        } else {
            rgb = clamp(rgb, 0.0, 1.0);
        }

        if (u.hasLUT > 0.5) {
            // Standard 3D LUT domain sampling (half-texel inset avoids edge clamping artifacts)
            float lutDim = float(lutTex.get_width());
            float3 lutCoord = (rgb * (lutDim - 1.0) + 0.5) / lutDim;
            rgb = lutTex.sample(linSamp, lutCoord).rgb;
        }

        // 7. Restrained Vignette (Mode 2 opaque rooms only) & Fine 16mm Film Grain
        if (u.vignetteStrength > 0.001 && u.hasOpaqueBg > 0.5) {
            float2 v = (in.uv - 0.5) * 1.45;
            float vig = 1.0 - clamp(dot(v, v) * u.vignetteStrength, 0.0, 0.42);
            rgb *= vig;
        }

        if (u.grainStrength > 0.0005) {
            float n = (hash12(in.pos.xy + fract(u.elapsedTime * 24.0) * 113.0) - 0.5) * 2.0;
            rgb = clamp(rgb + n * u.grainStrength, 0.0, 1.0);
        }

        // Re-premultiply cleanly for Mode 1 transparent macOS window
        if (u.hasOpaqueBg < 0.5) {
            return float4(rgb * alpha, alpha);
        }
        return float4(rgb, 1.0);
    }
    """
}
