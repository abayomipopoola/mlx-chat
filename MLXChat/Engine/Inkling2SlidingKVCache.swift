// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// Reads `(ringIndex, keep)` for a stock `MLXLMCommon.RotatingKVCache` via its public `metaState`.
func inkling2RingState(for cache: KVCache?, keyLength: Int) -> (ringIndex: Int?, keep: Int) {
    guard let rotating = cache as? RotatingKVCache else {
        return (nil, 0)
    }
    let meta = rotating.metaState
    guard meta.count >= 5, let keep = Int(meta[0]), let idx = Int(meta[4]) else {
        return (nil, 0)
    }
    let wrapped: Bool
    if meta.count >= 7, let flag = Bool(meta[6]) {
        wrapped = flag
    } else {
        wrapped = idx < keyLength && rotating.offset > idx
    }
    let ringIndex: Int? = (rotating.rewindCapacity == 0 && wrapped && idx < keyLength) ? idx : nil
    return (ringIndex, keep)
}

// MARK: - Local fused quantized linear projection cache

/// Local copy of `MLXLMCommon`'s package-internal `FusedQuantizedLinearProjectionCache`.
final class Inkling2FusedQuantizedLinearProjectionCache {
    private enum State {
        case unprepared
        case preparing
        case ready
        case ineligible
    }

    private var state = State.unprepared
    private(set) var fused: QuantizedLinear?

    func invalidate() {
        guard state != .preparing else { return }
        fused = nil
        state = .unprepared
    }

    @discardableResult
    func prepare(
        enabled: Bool,
        linears: [Linear],
        installSourceModules: ([Linear]) throws -> Void
    ) throws -> Bool {
        guard enabled else { return false }

        switch state {
        case .ready:
            return fused != nil
        case .preparing, .ineligible:
            return false
        case .unprepared:
            break
        }

        state = .preparing
        guard let projection = Self.fuse(linears),
            projection.sourceViews.count == linears.count
        else {
            state = .ineligible
            return false
        }

        do {
            try installSourceModules(projection.sourceViews)
        } catch let installationError {
            _ = try? installSourceModules(linears)
            fused = nil
            state = .ineligible
            throw installationError
        }

        fused = projection.fused
        state = .ready
        return true
    }

    private static func fuse(
        _ linears: [Linear]
    ) -> (fused: QuantizedLinear, sourceViews: [QuantizedLinear])? {
        guard linears.count > 1 else { return nil }

        let projections = linears.compactMap { $0 as? QuantizedLinear }
        guard projections.count == linears.count,
            zip(linears, projections).allSatisfy({ linear, projection in
                ObjectIdentifier(type(of: linear)) == ObjectIdentifier(QuantizedLinear.self)
                    && linear === projection
            }),
            let first = projections.first,
            first.bias == nil,
            first.globalScale == nil,
            first.weight.ndim == 2,
            first.weight.dim(0) == first.shape.0,
            first.scales.ndim == 2,
            first.scales.dim(0) == first.shape.0,
            first.biases == nil || first.biases?.shape == first.scales.shape
        else {
            return nil
        }

        let hasBiases = first.biases != nil
        guard
            projections.allSatisfy({ projection in
                projection.bias == nil
                    && projection.globalScale == nil
                    && projection.bits == first.bits
                    && projection.groupSize == first.groupSize
                    && projection.mode == first.mode
                    && projection.shape.1 == first.shape.1
                    && projection.weight.ndim == 2
                    && projection.weight.dim(0) == projection.shape.0
                    && projection.weight.dim(1) == first.weight.dim(1)
                    && projection.weight.dtype == first.weight.dtype
                    && projection.scales.ndim == 2
                    && projection.scales.dim(0) == projection.shape.0
                    && projection.scales.dim(1) == first.scales.dim(1)
                    && projection.scales.dtype == first.scales.dtype
                    && (projection.biases != nil) == hasBiases
                    && (projection.biases == nil || projection.biases?.shape == projection.scales.shape)
                    && projection.biases?.dtype == first.biases?.dtype
            })
        else {
            return nil
        }

        let fusedWeight = concatenated(projections.map(\.weight), axis: 0)
        let fusedScales = concatenated(projections.map(\.scales), axis: 0)
        let fusedBiases = hasBiases ? concatenated(projections.compactMap(\.biases), axis: 0) : nil

        eval(fusedWeight, fusedScales)
        if let fusedBiases { eval(fusedBiases) }

        let fused = QuantizedLinear(
            weight: fusedWeight, bias: nil, scales: fusedScales, biases: fusedBiases,
            groupSize: first.groupSize, bits: first.bits, mode: first.mode)
        fused.freeze()

        var start = 0
        let views = projections.map { projection in
            let end = start + projection.shape.0
            defer { start = end }
            let rows = start ..< end
            let view = QuantizedLinear(
                weight: fusedWeight[rows], bias: nil, scales: fusedScales[rows],
                biases: fusedBiases.map { $0[rows] }, groupSize: first.groupSize,
                bits: first.bits, mode: first.mode)
            view.freeze()
            return view
        }
        return (fused, views)
    }
}
