import Foundation
import simd

extension SceneGeometryBuilder {
    // MARK: - Quadratic Ground Surface & Walkable Grid

    static func evalGround(_ c: [Float], x: Float, z: Float) -> Float {
        c[0] + c[1] * x + c[2] * z + c[3] * x * x + c[4] * x * z + c[5] * z * z
    }

    static func fitQuadraticGround(points: [SIMD3<Float>], normals: [SIMD3<Float>]) -> [Float] {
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

    static func buildWalkableGrid(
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

    static func median(_ values: [Float]) -> Float {
        guard !values.isEmpty else { return 0 }
        let s = values.sorted()
        return s[s.count / 2]
    }
}
