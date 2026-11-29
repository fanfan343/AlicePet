import Foundation
import simd

/// Pure-Swift single-image 3D room geometry builder for AlicePet Picture-World.
/// Converts a metric depth map + vertical FOV directly into world camera extrinsics,
/// a fitted quadratic ground surface, and a 2D A* walkable occupancy grid (zero Python).
enum SceneGeometryBuilder {
    static let cellMeters: Float = 0.06
    static let groundFitBand: Float = 0.80
    static let groundTolerance: Float = 0.10
    static let obstacleMinH: Float = 0.16
    static let obstacleMaxH: Float = 1.85
    static let clearanceMeters: Float = 0.09
    static let opennessRadiusMeters: Float = 0.45

    struct BuiltGeometry {
        let camPos: SIMD3<Float>
        let camTarget: SIMD3<Float>
        let camUp: SIMD3<Float>
        let spawnWorld: SIMD3<Float>
        let walkBoundsMin: [Float]
        let walkBoundsMax: [Float]
        let walkableGrid: WalkableGrid
        let walkableCells: Int
        let floorInliers: Int
    }

    static func build(
        depthMeters: [Float],
        depthWidth: Int,
        depthHeight: Int,
        imageWidth: Int,
        imageHeight: Int,
        fovYDegrees: Float
    ) -> BuiltGeometry {
        let tanHalfY = tan(fovYDegrees * .pi / 360.0)
        let tanHalfX = tanHalfY * (Float(imageWidth) / max(Float(imageHeight), 1.0))

        // Strided 2D sampling keeps 1280x720 geometry fitting under ~35ms on M1 while preserving room structure.
        let stride = max(1, min(depthWidth, depthHeight) / 240)
        let sw = depthWidth / stride
        let sh = depthHeight / stride

        var ptsCam = [SIMD3<Float>](repeating: .zero, count: sw * sh)
        var validMask = [Bool](repeating: false, count: sw * sh)

        for j in 0..<sh {
            let py = min(depthHeight - 1, j * stride + stride / 2)
            let v = 1.0 - ((Float(py) + 0.5) / Float(depthHeight)) * 2.0
            for i in 0..<sw {
                let px = min(depthWidth - 1, i * stride + stride / 2)
                let d = depthMeters[py * depthWidth + px]
                let idx = j * sw + i
                if d.isFinite && d > 0.1 && d < 49.0 {
                    let u = ((Float(px) + 0.5) / Float(depthWidth)) * 2.0 - 1.0
                    ptsCam[idx] = SIMD3<Float>(u * tanHalfX * d, v * tanHalfY * d, -d)
                    validMask[idx] = true
                }
            }
        }

        // Compute right-handed camera-space surface normals (dp_dy x dp_dx -> +Y on floors, +Z toward cam).
        var normalsCam = [SIMD3<Float>](repeating: SIMD3<Float>(0, 0, 1), count: sw * sh)
        for j in 1..<(sh - 1) {
            for i in 1..<(sw - 1) {
                let idx = j * sw + i
                guard validMask[idx],
                      validMask[idx - 1], validMask[idx + 1],
                      validMask[idx - sw], validMask[idx + sw] else { continue }
                let dpDx = ptsCam[idx + 1] - ptsCam[idx - 1]
                let dpDy = ptsCam[idx + sw] - ptsCam[idx - sw]
                let n = simd_cross(dpDy, dpDx)
                let len = simd_length(n)
                if len > 1e-6 {
                    normalsCam[idx] = n / len
                }
            }
        }

        let (floorN, floorD, floorMask, floorCount) = fitFloorPlane(
            ptsCam: ptsCam, normalsCam: normalsCam, valid: validMask, width: sw, height: sh
        )
        let spawnCam = pickSpawnPoint(
            ptsCam: ptsCam, floorMask: floorMask, floorN: floorN, floorD: floorD, width: sw, height: sh
        )
        let (camPos, camTarget, camUp, rC2W) = buildWorldCamera(normalCam: floorN, spawnCam: spawnCam)

        // Transform valid points + normals into world coordinates.
        var worldPts: [SIMD3<Float>] = []
        var worldNormals: [SIMD3<Float>] = []
        worldPts.reserveCapacity(sw * sh)
        worldNormals.reserveCapacity(sw * sh)
        for idx in 0..<(sw * sh) where validMask[idx] {
            worldPts.append(rC2W * (ptsCam[idx] - spawnCam))
            worldNormals.append(rC2W * normalsCam[idx])
        }

        let groundCoef = fitQuadraticGround(points: worldPts, normals: worldNormals)
        let gridResult = buildWalkableGrid(points: worldPts, ground: groundCoef)

        return BuiltGeometry(
            camPos: camPos,
            camTarget: camTarget,
            camUp: camUp,
            spawnWorld: SIMD3<Float>(gridResult.spawn.x, 0, gridResult.spawn.y),
            walkBoundsMin: gridResult.boundsMin,
            walkBoundsMax: gridResult.boundsMax,
            walkableGrid: gridResult.grid,
            walkableCells: gridResult.walkableCount,
            floorInliers: floorCount
        )
    }

    // MARK: - Floor Plane & World Camera

    private static func fitFloorPlane(
        ptsCam: [SIMD3<Float>],
        normalsCam: [SIMD3<Float>],
        valid: [Bool],
        width: Int,
        height: Int
    ) -> (SIMD3<Float>, Float, [Bool], Int) {
        let minYRow = Int(Float(height) * 0.42)
        var upIndices: [Int] = []
        upIndices.reserveCapacity(width * height / 3)

        for j in minYRow..<height {
            for i in 0..<width {
                let idx = j * width + i
                guard valid[idx] else { continue }
                let zDist = -ptsCam[idx].z
                if zDist > 0.6 && zDist < 12.0 && normalsCam[idx].y > 0.72 {
                    upIndices.append(idx)
                }
            }
        }

        var nUp = simd_normalize(SIMD3<Float>(0, 0.94, 0.34))
        var dFloor: Float = 1.30

        if upIndices.count >= 80 {
            var nxs = [Float](); var nys = [Float](); var nzs = [Float]()
            nxs.reserveCapacity(upIndices.count); nys.reserveCapacity(upIndices.count); nzs.reserveCapacity(upIndices.count)
            for idx in upIndices {
                nxs.append(normalsCam[idx].x)
                nys.append(normalsCam[idx].y)
                nzs.append(normalsCam[idx].z)
            }
            var nMed = SIMD3<Float>(median(nxs), median(nys), median(nzs))
            if simd_length(nMed) > 1e-4 {
                nMed = simd_normalize(nMed)
                if nMed.y < 0 { nMed = -nMed }
                nUp = nMed

                var heights: [Float] = []
                heights.reserveCapacity(upIndices.count)
                for idx in upIndices {
                    let h = -simd_dot(ptsCam[idx], nUp)
                    if h > 0.5 && h < 3.8 { heights.append(h) }
                }
                if heights.count >= 40 {
                    heights.sort()
                    let hi = heights[min(heights.count - 1, Int(Float(heights.count) * 0.92))]
                    let band = heights.filter { $0 >= hi - 0.18 && $0 <= hi + 0.12 }
                    dFloor = band.count >= 15 ? band[band.count / 2] : hi

                    // Refine plane normal via 3x3 covariance smallest eigenvector on floor inliers.
                    var inliers: [SIMD3<Float>] = []
                    for idx in upIndices {
                        let h = -simd_dot(ptsCam[idx], nUp)
                        if abs(h - dFloor) < 0.12 { inliers.append(ptsCam[idx]) }
                    }
                    if inliers.count >= 60, let refined = refinePlaneNormal(points: inliers, initialNormal: nUp) {
                        nUp = refined.normal
                        dFloor = refined.d
                    }
                }
            }
        }

        var floorMask = [Bool](repeating: false, count: width * height)
        var floorCount = 0
        let maskMinY = Int(Float(height) * 0.40)
        for j in maskMinY..<height {
            for i in 0..<width {
                let idx = j * width + i
                if valid[idx] && abs(simd_dot(ptsCam[idx], nUp) + dFloor) < 0.10 {
                    floorMask[idx] = true
                    floorCount += 1
                }
            }
        }
        return (nUp, dFloor, floorMask, floorCount)
    }

    private static func refinePlaneNormal(points: [SIMD3<Float>], initialNormal: SIMD3<Float>) -> (normal: SIMD3<Float>, d: Float)? {
        var mean = SIMD3<Double>.zero
        for p in points { mean += SIMD3<Double>(Double(p.x), Double(p.y), Double(p.z)) }
        mean /= Double(points.count)

        var c00 = 0.0, c01 = 0.0, c02 = 0.0, c11 = 0.0, c12 = 0.0, c22 = 0.0
        for p in points {
            let dx = Double(p.x) - mean.x, dy = Double(p.y) - mean.y, dz = Double(p.z) - mean.z
            c00 += dx * dx; c01 += dx * dy; c02 += dx * dz
            c11 += dy * dy; c12 += dy * dz; c22 += dz * dz
        }
        let invN = 1.0 / Double(points.count)
        let C = simd_double3x3(rows: [
            SIMD3<Double>(c00 * invN, c01 * invN, c02 * invN),
            SIMD3<Double>(c01 * invN, c11 * invN, c12 * invN),
            SIMD3<Double>(c02 * invN, c12 * invN, c22 * invN),
        ])
        let trace = C[0][0] + C[1][1] + C[2][2]
        guard trace > 1e-8 else { return nil }
        // Power iteration on (trace * I - C) converges directly to the smallest eigenvector of C.
        let shifted = simd_double3x3(rows: [
            SIMD3<Double>(trace - C[0][0], -C[0][1], -C[0][2]),
            SIMD3<Double>(-C[1][0], trace - C[1][1], -C[1][2]),
            SIMD3<Double>(-C[2][0], -C[2][1], trace - C[2][2]),
        ])
        var v = simd_normalize(SIMD3<Double>(Double(initialNormal.x), Double(initialNormal.y), Double(initialNormal.z)))
        for _ in 0..<24 {
            let next = shifted * v
            let len = simd_length(next)
            guard len > 1e-12 else { return nil }
            v = next / len
        }
        var nRef = SIMD3<Float>(Float(v.x), Float(v.y), Float(v.z))
        if nRef.y < 0 { nRef = -nRef }
        guard nRef.y >= 0.75 && simd_dot(nRef, initialNormal) > 0.90 else { return nil }
        let centroid = SIMD3<Float>(Float(mean.x), Float(mean.y), Float(mean.z))
        return (nRef, -simd_dot(nRef, centroid))
    }

    private static func pickSpawnPoint(
        ptsCam: [SIMD3<Float>],
        floorMask: [Bool],
        floorN: SIMD3<Float>,
        floorD: Float,
        width: Int,
        height: Int
    ) -> SIMD3<Float> {
        let minX = Int(Float(width) * 0.30), maxX = Int(Float(width) * 0.70)
        var centerPts: [SIMD3<Float>] = []
        var allFloor: [SIMD3<Float>] = []
        for j in 0..<height {
            for i in 0..<width where floorMask[j * width + i] {
                let p = ptsCam[j * width + i]
                allFloor.append(p)
                if i > minX && i < maxX { centerPts.append(p) }
            }
        }
        let pool = centerPts.count >= 20 ? centerPts : allFloor
        if pool.count >= 10 {
            let zs = pool.map { -$0.z }.sorted()
            let targetZ = min(max(zs[Int(Float(zs.count) * 0.45)], 2.0), 3.8)
            var best = pool[0]
            var bestScore = Float.greatestFiniteMagnitude
            for p in pool {
                let s = abs(p.x) * 1.5 + abs((-p.z) - targetZ)
                if s < bestScore { bestScore = s; best = p }
            }
            let dist = simd_dot(floorN, best) + floorD
            return best - dist * floorN
        }
        let ray = SIMD3<Float>(0, -0.35, -1.0)
        let denom = simd_dot(floorN, ray)
        let t = min(max(abs(denom) > 1e-4 ? -floorD / denom : 2.6, 1.8), 4.0)
        return ray * t
    }

    private static func buildWorldCamera(
        normalCam: SIMD3<Float>,
        spawnCam: SIMD3<Float>
    ) -> (SIMD3<Float>, SIMD3<Float>, SIMD3<Float>, simd_float3x3) {
        let upCam = simd_normalize(normalCam)
        let camFwd = SIMD3<Float>(0, 0, -1)
        var fwdHoriz = camFwd - simd_dot(camFwd, upCam) * upCam
        fwdHoriz = simd_length(fwdHoriz) < 1e-4 ? camFwd : simd_normalize(fwdHoriz)
        let rightCam = simd_normalize(simd_cross(fwdHoriz, upCam))
        let zWorldInCam = -fwdHoriz
        let rW2C = simd_float3x3(columns: (rightCam, upCam, zWorldInCam))
        let rC2W = rW2C.transpose
        let camPos = rC2W * (-spawnCam)
        let camFwdW = rC2W * camFwd
        let camUpW = rC2W * SIMD3<Float>(0, 1, 0)
        return (camPos, camPos + camFwdW * 2.5, camUpW, rC2W)
    }
}
