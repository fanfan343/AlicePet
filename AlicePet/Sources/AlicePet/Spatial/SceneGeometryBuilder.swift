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

    // MARK: - Quadratic Ground Surface & Walkable Grid

    private static func evalGround(_ c: [Float], x: Float, z: Float) -> Float {
        c[0] + c[1] * x + c[2] * z + c[3] * x * x + c[4] * x * z + c[5] * z * z
    }

    private static func fitQuadraticGround(points: [SIMD3<Float>], normals: [SIMD3<Float>]) -> [Float] {
        var seed: [SIMD3<Float>] = []
        seed.reserveCapacity(points.count / 3)
        for i in 0..<points.count {
            if normals[i].y > 0.5 && abs(points[i].y) <= groundFitBand {
                seed.append(points[i])
            }
        }
        guard seed.count >= 100 else { return [0, 0, 0, 0, 0, 0] }

        var coef: [Float] = [0, 0, 0, 0, 0, 0]
        for _ in 0..<3 {
            let resids = seed.map { $0.y - evalGround(coef, x: $0.x, z: $0.z) }
            let mean = resids.reduce(0, +) / Float(resids.count)
            let varSum = resids.reduce(0) { $0 + ($1 - mean) * ($1 - mean) }
            let thresh = max(0.06, 2.0 * sqrt(varSum / Float(resids.count)))

            var ata = [Double](repeating: 0, count: 36)
            var atb = [Double](repeating: 0, count: 6)
            var kept = 0
            for idx in 0..<seed.count where abs(resids[idx]) <= thresh {
                let x = Double(seed[idx].x), z = Double(seed[idx].z), y = Double(seed[idx].y)
                let phi = [1.0, x, z, x * x, x * z, z * z]
                for r in 0..<6 {
                    atb[r] += phi[r] * y
                    for c in 0..<6 { ata[r * 6 + c] += phi[r] * phi[c] }
                }
                kept += 1
            }
            guard kept >= 80, let solved = solveLinear6x6(ata, atb) else { break }
            coef = solved.map { Float($0) }
        }
        let rms = sqrt(seed.reduce(Float(0)) { acc, p in
            let d = p.y - evalGround(coef, x: p.x, z: p.z); return acc + d * d
        } / Float(seed.count))
        return rms > 0.35 ? [0, 0, 0, 0, 0, 0] : coef
    }

    private static func solveLinear6x6(_ aIn: [Double], _ bIn: [Double]) -> [Double]? {
        var a = aIn
        var b = bIn
        for i in 0..<6 { a[i * 6 + i] += 1e-6 }
        for col in 0..<6 {
            var pivot = col
            for row in (col + 1)..<6 where abs(a[row * 6 + col]) > abs(a[pivot * 6 + col]) { pivot = row }
            guard abs(a[pivot * 6 + col]) > 1e-10 else { return nil }
            if pivot != col {
                for k in col..<6 { a.swapAt(col * 6 + k, pivot * 6 + k) }
                b.swapAt(col, pivot)
            }
            let diag = a[col * 6 + col]
            for row in (col + 1)..<6 {
                let factor = a[row * 6 + col] / diag
                for k in col..<6 { a[row * 6 + k] -= factor * a[col * 6 + k] }
                b[row] -= factor * b[col]
            }
        }
        var x = [Double](repeating: 0, count: 6)
        for row in stride(from: 5, through: 0, by: -1) {
            var s = b[row]
            for k in (row + 1)..<6 { s -= a[row * 6 + k] * x[k] }
            x[row] = s / a[row * 6 + row]
        }
        return x
    }

    private static func buildWalkableGrid(
        points: [SIMD3<Float>],
        ground: [Float]
    ) -> (grid: WalkableGrid, spawn: SIMD2<Float>, boundsMin: [Float], boundsMax: [Float], walkableCount: Int) {
        var floorPts: [SIMD2<Float>] = []
        var obsPts: [SIMD2<Float>] = []
        for p in points {
            let h = p.y - evalGround(ground, x: p.x, z: p.z)
            if h <= groundTolerance {
                if abs(p.x) <= 12.0 && abs(p.z) <= 12.0 { floorPts.append(SIMD2<Float>(p.x, p.z)) }
            } else if h >= obstacleMinH && h <= obstacleMaxH {
                if abs(p.x) <= 12.5 && abs(p.z) <= 12.5 { obsPts.append(SIMD2<Float>(p.x, p.z)) }
            }
        }
        guard floorPts.count >= 60 else {
            let n = 41
            let rows = (0..<n).map { j in
                String((0..<n).map { i in (abs(i - 20) <= 12 && abs(j - 20) <= 12) ? "1" : "0" })
            }
            return (WalkableGrid(origin: [-1.2, -1.2], cellSize: cellMeters, width: n, height: n, rows: rows, groundSurface: ground),
                    .zero, [-1.0, -1.0], [1.0, 1.0], 625)
        }

        let pad: Float = 0.55
        var minX = Float.greatestFiniteMagnitude, minZ = Float.greatestFiniteMagnitude
        var maxX = -Float.greatestFiniteMagnitude, maxZ = -Float.greatestFiniteMagnitude
        for p in floorPts {
            if p.x < minX { minX = p.x }; if p.x > maxX { maxX = p.x }
            if p.y < minZ { minZ = p.y }; if p.y > maxZ { maxZ = p.y }
        }
        minX -= pad; minZ -= pad
        maxX = min(maxX + pad, minX + 24.0); maxZ = min(maxZ + pad, minZ + 24.0)
        let w = max(8, Int(ceil((maxX - minX) / cellMeters)))
        let h = max(8, Int(ceil((maxZ - minZ) / cellMeters)))

        var floorCounts = [Int](repeating: 0, count: w * h)
        for p in floorPts {
            let i = Int(floor((p.x - minX) / cellMeters)), j = Int(floor((p.y - minZ) / cellMeters))
            if i >= 0 && i < w && j >= 0 && j < h { floorCounts[j * w + i] += 1 }
        }
        var obsCounts = [Int](repeating: 0, count: w * h)
        for p in obsPts {
            let i = Int(floor((p.x - minX) / cellMeters)), j = Int(floor((p.y - minZ) / cellMeters))
            if i >= 0 && i < w && j >= 0 && j < h { obsCounts[j * w + i] += 1 }
        }

        var floor = floorCounts.map { $0 >= 1 }
        floor = morphDilate(floor, w: w, h: h)
        floor = morphErode(floor, w: w, h: h)

        var obs = obsCounts.map { $0 >= 2 }
        obs = morphErode(obs, w: w, h: h)
        obs = morphDilate(obs, w: w, h: h)
        let clearanceIters = max(1, Int((clearanceMeters / cellMeters).rounded()))
        for _ in 0..<clearanceIters { obs = morphDilate(obs, w: w, h: h) }

        var free = [Bool](repeating: false, count: w * h)
        for k in 0..<(w * h) { free[k] = floor[k] && !obs[k] }
        let reachable = keepReachableComponent(free, w: w, h: h, minX: minX, minZ: minZ)

        var rows: [String] = []
        rows.reserveCapacity(h)
        var bMinX = Float.greatestFiniteMagnitude, bMinZ = Float.greatestFiniteMagnitude
        var bMaxX = -Float.greatestFiniteMagnitude, bMaxZ = -Float.greatestFiniteMagnitude
        var count = 0
        var bestSpawn = SIMD2<Float>(0, 0)
        var bestDist2 = Float.greatestFiniteMagnitude
        for j in 0..<h {
            var chars = [Character]()
            chars.reserveCapacity(w)
            let z = minZ + (Float(j) + 0.5) * cellMeters
            for i in 0..<w {
                let ok = reachable[j * w + i]
                chars.append(ok ? "1" : "0")
                if ok {
                    let x = minX + (Float(i) + 0.5) * cellMeters
                    count += 1
                    if x < bMinX { bMinX = x }; if x > bMaxX { bMaxX = x }
                    if z < bMinZ { bMinZ = z }; if z > bMaxZ { bMaxZ = z }
                    let d2 = x * x + z * z
                    if d2 < bestDist2 { bestDist2 = d2; bestSpawn = SIMD2<Float>(x, z) }
                }
            }
            rows.append(String(chars))
        }
        let bMin = count > 0 ? [bMinX + 0.06, bMinZ + 0.06] : [-1.0, -1.0]
        let bMax = count > 0 ? [bMaxX - 0.06, bMaxZ - 0.06] : [1.0, 1.0]
        let grid = WalkableGrid(origin: [minX, minZ], cellSize: cellMeters, width: w, height: h, rows: rows, groundSurface: ground)
        return (grid, bestSpawn, bMin, bMax, count)
    }

    private static func morphDilate(_ src: [Bool], w: Int, h: Int) -> [Bool] {
        var out = [Bool](repeating: false, count: w * h)
        for j in 0..<h {
            for i in 0..<w where src[j * w + i] {
                for dj in -1...1 {
                    let nj = j + dj; guard nj >= 0 && nj < h else { continue }
                    for di in -1...1 {
                        let ni = i + di; guard ni >= 0 && ni < w else { continue }
                        out[nj * w + ni] = true
                    }
                }
            }
        }
        return out
    }

    private static func morphErode(_ src: [Bool], w: Int, h: Int) -> [Bool] {
        var out = [Bool](repeating: false, count: w * h)
        for j in 1..<(h - 1) {
            for i in 1..<(w - 1) where src[j * w + i] {
                var all = true
                outer: for dj in -1...1 {
                    for di in -1...1 where !src[(j + dj) * w + (i + di)] { all = false; break outer }
                }
                out[j * w + i] = all
            }
        }
        return out
    }

    private static func keepReachableComponent(_ free: [Bool], w: Int, h: Int, minX: Float, minZ: Float) -> [Bool] {
        var labels = [Int](repeating: 0, count: w * h)
        var compSizes: [Int] = [0]
        var nextLabel = 1
        var queue: [Int] = []
        for idx in 0..<(w * h) where free[idx] && labels[idx] == 0 {
            let lbl = nextLabel; nextLabel += 1
            var size = 0
            queue.removeAll(keepingCapacity: true)
            queue.append(idx); labels[idx] = lbl
            var head = 0
            while head < queue.count {
                let cur = queue[head]; head += 1; size += 1
                let ci = cur % w, cj = cur / w
                for dj in -1...1 {
                    let nj = cj + dj; guard nj >= 0 && nj < h else { continue }
                    for di in -1...1 where di != 0 || dj != 0 {
                        let ni = ci + di; guard ni >= 0 && ni < w else { continue }
                        let nIdx = nj * w + ni
                        if free[nIdx] && labels[nIdx] == 0 { labels[nIdx] = lbl; queue.append(nIdx) }
                    }
                }
            }
            compSizes.append(size)
        }
        guard nextLabel > 1 else { return free }
        let si = min(max(Int(floor((0 - minX) / cellMeters)), 0), w - 1)
        let sj = min(max(Int(floor((0 - minZ) / cellMeters)), 0), h - 1)
        var target = labels[sj * w + si]
        if target == 0 {
            var bestLbl = 1
            for lbl in 1..<compSizes.count where compSizes[lbl] > compSizes[bestLbl] { bestLbl = lbl }
            target = bestLbl
        }
        return labels.map { $0 == target }
    }

    private static func median(_ values: [Float]) -> Float {
        guard !values.isEmpty else { return 0 }
        let s = values.sorted()
        return s[s.count / 2]
    }
}
