import CoreImage
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXVLM

public struct Qwen4MoEVisionConfiguration: Codable, Sendable, Equatable {
    public var modelType = "qwen4_moe_vision"
    public var depth = 27
    public var hiddenSize = 1152
    public var intermediateSize = 4304
    public var outHiddenSize = 2048
    public var numHeads = 16
    public var inChannels = 3
    public var patchSize = 16
    public var spatialMergeSize = 2
    public var temporalPatchSize = 2
    public var numPositionEmbeddings = 2304
    public var hiddenAct = "gelu_pytorch_tanh"
    public var deepstackVisualIndexes: [Int] = []

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type", depth, hiddenSize = "hidden_size"
        case intermediateSize = "intermediate_size", outHiddenSize = "out_hidden_size"
        case numHeads = "num_heads", inChannels = "in_channels", patchSize = "patch_size"
        case spatialMergeSize = "spatial_merge_size", temporalPatchSize = "temporal_patch_size"
        case numPositionEmbeddings = "num_position_embeddings", hiddenAct = "hidden_act"
        case deepstackVisualIndexes = "deepstack_visual_indexes"
    }

    public init(
        depth: Int = 27, hiddenSize: Int = 1152, intermediateSize: Int = 4304,
        outHiddenSize: Int = 2048, numHeads: Int = 16, inChannels: Int = 3,
        patchSize: Int = 16, spatialMergeSize: Int = 2, temporalPatchSize: Int = 2,
        numPositionEmbeddings: Int = 2304, hiddenAct: String = "gelu_pytorch_tanh"
    ) {
        self.depth = depth; self.hiddenSize = hiddenSize; self.intermediateSize = intermediateSize
        self.outHiddenSize = outHiddenSize; self.numHeads = numHeads; self.inChannels = inChannels
        self.patchSize = patchSize; self.spatialMergeSize = spatialMergeSize
        self.temporalPatchSize = temporalPatchSize; self.numPositionEmbeddings = numPositionEmbeddings
        self.hiddenAct = hiddenAct
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        modelType = try c.decodeIfPresent(String.self, forKey: .modelType) ?? modelType
        depth = try c.decodeIfPresent(Int.self, forKey: .depth) ?? depth
        hiddenSize = try c.decodeIfPresent(Int.self, forKey: .hiddenSize) ?? hiddenSize
        intermediateSize = try c.decodeIfPresent(Int.self, forKey: .intermediateSize) ?? intermediateSize
        outHiddenSize = try c.decodeIfPresent(Int.self, forKey: .outHiddenSize) ?? outHiddenSize
        numHeads = try c.decodeIfPresent(Int.self, forKey: .numHeads) ?? numHeads
        inChannels = try c.decodeIfPresent(Int.self, forKey: .inChannels) ?? inChannels
        patchSize = try c.decodeIfPresent(Int.self, forKey: .patchSize) ?? patchSize
        spatialMergeSize = try c.decodeIfPresent(Int.self, forKey: .spatialMergeSize) ?? spatialMergeSize
        temporalPatchSize = try c.decodeIfPresent(Int.self, forKey: .temporalPatchSize) ?? temporalPatchSize
        numPositionEmbeddings = try c.decodeIfPresent(Int.self, forKey: .numPositionEmbeddings) ?? numPositionEmbeddings
        hiddenAct = try c.decodeIfPresent(String.self, forKey: .hiddenAct) ?? hiddenAct
        deepstackVisualIndexes = try c.decodeIfPresent([Int].self, forKey: .deepstackVisualIndexes) ?? []
    }
}

public enum Qwen4MoEVisionError: LocalizedError, Equatable {
    case featureTokenMismatch(expected: Int, actual: Int)
    case missingVisionTower
    case invalidChatTemplateInput(String)

    public var errorDescription: String? {
        switch self {
        case .featureTokenMismatch(let e, let a): "Vision feature count (\(a)) != placeholder count (\(e))."
        case .missingVisionTower: "This Qwen4 checkpoint does not include a vision tower."
        case .invalidChatTemplateInput(let msg): "Qwen4 chat template error: \(msg)"
        }
    }
}

func qwen4RotateHalf(_ x: MLXArray) -> MLXArray {
    let h = x.dim(-1) / 2
    return concatenated([-x[.ellipsis, h...], x[.ellipsis, 0 ..< h]], axis: -1)
}

private func qwen4EnsureFusedSDPA(q: MLXArray, k: MLXArray, v: MLXArray, scale: Float) -> MLXArray {
    let d = q.dim(q.ndim - 1)
    let target = [64, 80, 128].first(where: { d <= $0 }) ?? d
    if target == d {
        return MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: scale, mask: .none)
    }
    let w: [IntOrPair] = [0, 0, 0, .init((0, target - d))]
    return MLXFast.scaledDotProductAttention(
        queries: MLX.padded(q, widths: w), keys: MLX.padded(k, widths: w),
        values: MLX.padded(v, widths: w), scale: scale, mask: .none
    )[.ellipsis, ..<d]
}

// MARK: - Vision Tower

final class Qwen4MoEPatchEmbed: Module, UnaryLayer {
    @ModuleInfo(key: "proj") var proj: Linear
    let inputDims: Int
    init(_ cfg: Qwen4MoEVisionConfiguration) {
        inputDims = cfg.inChannels * cfg.temporalPatchSize * cfg.patchSize * cfg.patchSize
        _proj.wrappedValue = Linear(inputDims, cfg.hiddenSize, bias: true)
        super.init()
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray { proj(x.reshaped(-1, inputDims)) }
}

final class Qwen4MoEPatchMerger: Module, UnaryLayer {
    let mergedDim: Int
    @ModuleInfo(key: "norm") var norm: LayerNorm
    @ModuleInfo(key: "linear_fc1") var linear1: Linear
    @ModuleInfo(key: "linear_fc2") var linear2: Linear
    let act = GELU()
    init(_ cfg: Qwen4MoEVisionConfiguration) {
        mergedDim = cfg.hiddenSize * cfg.spatialMergeSize * cfg.spatialMergeSize
        _norm.wrappedValue = LayerNorm(dimensions: cfg.hiddenSize, eps: 1e-6)
        _linear1.wrappedValue = Linear(mergedDim, mergedDim, bias: true)
        _linear2.wrappedValue = Linear(mergedDim, cfg.outHiddenSize, bias: true)
        super.init()
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray { linear2(act(linear1(norm(x).reshaped(-1, mergedDim)))) }
}

private final class Qwen4MoEVisionAttention: Module {
    let numHeads, headDim: Int
    let scale: Float
    @ModuleInfo(key: "qkv") var qkv: Linear
    @ModuleInfo(key: "proj") var proj: Linear
    init(dim: Int, numHeads: Int) {
        self.numHeads = numHeads; self.headDim = dim / numHeads; self.scale = pow(Float(headDim), -0.5)
        _qkv.wrappedValue = Linear(dim, 3 * dim, bias: true)
        _proj.wrappedValue = Linear(dim, dim, bias: true)
        super.init()
    }
    func callAsFunction(_ x: MLXArray, cuSeqlens: MLXArray, freqs: MLXArray) -> MLXArray {
        let n = x.dim(0)
        let parts = split(qkv(x).reshaped(n, 3, numHeads, headDim).transposed(1, 0, 2, 3), parts: 3, axis: 0)
        let c = tiled(expandedDimensions(cos(freqs), axis: 1), repetitions: [1, 1, 2])
        let s = tiled(expandedDimensions(sin(freqs), axis: 1), repetitions: [1, 1, 2])
        func rot(_ t: MLXArray) -> MLXArray { ((t * c) + (qwen4RotateHalf(t) * s)).asType(t.dtype) }
        let q = rot(parts[0][0]).reshaped(1, n, numHeads, headDim).transposed(0, 2, 1, 3)
        let k = rot(parts[1][0]).reshaped(1, n, numHeads, headDim).transposed(0, 2, 1, 3)
        let v = parts[2][0].reshaped(1, n, numHeads, headDim).transposed(0, 2, 1, 3)
        let lens = cuSeqlens.asType(.int32).asArray(Int32.self).map(Int.init)
        let chunks = (1 ..< lens.count).compactMap { i -> MLXArray? in
            let (lo, hi) = (lens[i - 1], lens[i])
            guard hi > lo else { return nil }
            return qwen4EnsureFusedSDPA(
                q: q[0..., 0..., lo ..< hi, 0...], k: k[0..., 0..., lo ..< hi, 0...],
                v: v[0..., 0..., lo ..< hi, 0...], scale: scale)
        }
        return proj(concatenated(chunks, axis: 2).transposed(0, 2, 1, 3).reshaped(n, -1))
    }
}

private final class Qwen4MoEVisionMLP: Module, UnaryLayer {
    @ModuleInfo(key: "linear_fc1") var linear1: Linear
    @ModuleInfo(key: "linear_fc2") var linear2: Linear
    let act: GELU
    init(dim: Int, hiddenDim: Int, hiddenAct: String) {
        _linear1.wrappedValue = Linear(dim, hiddenDim, bias: true)
        _linear2.wrappedValue = Linear(hiddenDim, dim, bias: true)
        act = GELU(approximation: hiddenAct == "gelu_pytorch_tanh" || hiddenAct == "gelu_new"
            ? .tanh : (hiddenAct == "gelu_fast" ? .fast : .none))
        super.init()
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray { linear2(act(linear1(x))) }
}

private final class Qwen4MoEVisionBlock: Module {
    @ModuleInfo(key: "norm1") var norm1: LayerNorm
    @ModuleInfo(key: "norm2") var norm2: LayerNorm
    @ModuleInfo(key: "attn") var attn: Qwen4MoEVisionAttention
    @ModuleInfo(key: "mlp") var mlp: Qwen4MoEVisionMLP
    init(_ cfg: Qwen4MoEVisionConfiguration) {
        _norm1.wrappedValue = LayerNorm(dimensions: cfg.hiddenSize, eps: 1e-6)
        _norm2.wrappedValue = LayerNorm(dimensions: cfg.hiddenSize, eps: 1e-6)
        _attn.wrappedValue = Qwen4MoEVisionAttention(dim: cfg.hiddenSize, numHeads: cfg.numHeads)
        _mlp.wrappedValue = Qwen4MoEVisionMLP(dim: cfg.hiddenSize, hiddenDim: cfg.intermediateSize, hiddenAct: cfg.hiddenAct)
        super.init()
    }
    func callAsFunction(_ h: MLXArray, cuSeqlens: MLXArray, freqs: MLXArray) -> MLXArray {
        let m = h + attn(norm1(h), cuSeqlens: cuSeqlens, freqs: freqs)
        return m + mlp(norm2(m))
    }
}

public final class Qwen4MoEVisionModel: Module {
    public let config: Qwen4MoEVisionConfiguration
    let numGridPerSide: Int
    private let rotaryDim: Int
    @ModuleInfo(key: "patch_embed") var patchEmbed: Qwen4MoEPatchEmbed
    @ModuleInfo(key: "pos_embed") var posEmbed: Embedding
    @ModuleInfo(key: "blocks") fileprivate var blocks: [Qwen4MoEVisionBlock]
    @ModuleInfo(key: "merger") var merger: Qwen4MoEPatchMerger

    public init(_ config: Qwen4MoEVisionConfiguration) {
        self.config = config
        numGridPerSide = max(1, Int(sqrt(Double(config.numPositionEmbeddings))))
        rotaryDim = (config.hiddenSize / config.numHeads) / 2
        _patchEmbed.wrappedValue = Qwen4MoEPatchEmbed(config)
        _posEmbed.wrappedValue = Embedding(embeddingCount: config.numPositionEmbeddings, dimensions: config.hiddenSize)
        _blocks.wrappedValue = (0 ..< config.depth).map { _ in Qwen4MoEVisionBlock(config) }
        _merger.wrappedValue = Qwen4MoEPatchMerger(config)
        super.init()
    }

    public static func sanitizePatchEmbedWeight(_ weight: MLXArray, inChannels: Int) -> MLXArray {
        guard weight.ndim == 5 else { return weight }
        let out = weight.dim(0)
        return weight.dim(4) == inChannels
            ? weight.movedAxis(source: 4, destination: 1).reshaped(out, -1) : weight.reshaped(out, -1)
    }

    private func rotaryPositionEmbedding(_ grids: [THW]) -> MLXArray {
        guard let maxHW = grids.map({ max($0.h, $0.w) }).max(), maxHW > 0 else { return MLXArray.zeros([1, 1], dtype: .float32) }
        let inv = 1.0 / pow(MLXArray(Float(10_000)), MLXArray(stride(from: 0, to: rotaryDim, by: 2)).asType(.float32) / Float(rotaryDim))
        let tbl = outer(MLXArray(0 ..< maxHW).asType(inv.dtype), inv)
        let m = config.spatialMergeSize, ms = MLXArray(Int32(m)), intra = MLXArray(0 ..< m).asType(.int32)
        var coords: [MLXArray] = []
        for g in grids where g.h >= m && g.w >= m {
            let (mh, mw) = (g.h / m, g.w / m)
            let hi = broadcast(MLXArray(0 ..< mh).asType(.int32).reshaped(mh, 1, 1, 1) * ms + intra.reshaped(1, 1, m, 1), to: [mh, mw, m, m]).flattened()
            let wi = broadcast(MLXArray(0 ..< mw).asType(.int32).reshaped(1, mw, 1, 1) * ms + intra.reshaped(1, 1, 1, m), to: [mh, mw, m, m]).flattened()
            let c = stacked([hi, wi], axis: -1)
            coords.append(g.t > 1 ? tiled(c, repetitions: [g.t, 1]) : c)
        }
        guard !coords.isEmpty else { return MLXArray.zeros([0, tbl.dim(-1) * 2], dtype: tbl.dtype) }
        let cat = concatenated(coords, axis: 0)
        return concatenated([tbl[cat[0..., 0].asType(.int32), 0...], tbl[cat[0..., 1].asType(.int32), 0...]], axis: -1)
    }

    private func positionalEmbeddings(_ grids: [THW]) -> MLXArray {
        let d = config.hiddenSize, maxI = max(0, numGridPerSide - 1)
        var cIdx: [[MLXArray]] = Array(repeating: [], count: 4), cWt: [[MLXArray]] = Array(repeating: [], count: 4)
        for g in grids {
            let hL = MLXArray(0 ..< g.h).asType(.float32) * MLXArray(Float(maxI)) / MLXArray(Float(max(1, g.h - 1)))
            let wL = MLXArray(0 ..< g.w).asType(.float32) * MLXArray(Float(maxI)) / MLXArray(Float(max(1, g.w - 1)))
            let (hF, wF) = (hL.asType(.int32), wL.asType(.int32))
            let (hC, wC) = (minimum(hF + 1, maxI), minimum(wF + 1, maxI))
            let (dh, dw) = (expandedDimensions(hL - hF.asType(.float32), axis: 1), expandedDimensions(wL - wF.asType(.float32), axis: 0))
            let (bH, bHC) = (expandedDimensions(hF, axis: 1) * numGridPerSide, expandedDimensions(hC, axis: 1) * numGridPerSide)
            let (wFE, wCE) = (expandedDimensions(wF, axis: 0), expandedDimensions(wC, axis: 0))
            for (k, pair) in [(bH + wFE, (1 - dh) * (1 - dw)), (bH + wCE, (1 - dh) * dw), (bHC + wFE, dh * (1 - dw)), (bHC + wCE, dh * dw)].enumerated() {
                cIdx[k].append(pair.0.flattened()); cWt[k].append(pair.1.flattened())
            }
        }
        guard !cIdx[0].isEmpty else { return MLXArray.zeros([0, d], dtype: posEmbed.weight.dtype) }
        var pos = MLXArray.zeros([cIdx[0].reduce(0) { $0 + $1.dim(0) }, d], dtype: posEmbed.weight.dtype)
        for k in 0 ..< 4 {
            pos = pos + posEmbed(concatenated(cIdx[k]).asType(.int32)) * expandedDimensions(concatenated(cWt[k]).asType(posEmbed.weight.dtype), axis: -1)
        }
        let m = config.spatialMergeSize
        var out: [MLXArray] = [], off = 0
        for g in grids {
            let sz = g.h * g.w
            out.append(tiled(pos[off ..< (off + sz), 0...], repetitions: [g.t, 1])
                .reshaped(g.t, g.h / m, m, g.w / m, m, d).transposed(0, 1, 3, 2, 4, 5).reshaped(-1, d))
            off += sz
        }
        return concatenated(out, axis: 0)
    }

    public func callAsFunction(_ pixelValues: MLXArray, gridTHW: [THW]) -> MLXArray {
        var h = patchEmbed(pixelValues) + positionalEmbeddings(gridTHW)
        let freqs = rotaryPositionEmbedding(gridTHW)
        let seqs = gridTHW.map { tiled(MLXArray($0.h * $0.w), repetitions: [$0.t]) }
        let cum = seqs.isEmpty ? MLXArray([Int32(0)])
            : padded(concatenated(seqs).asType(.int32).cumsum(), widths: [IntOrPair((1, 0))], value: MLXArray(Int32(0)))
        for block in blocks { h = block(h, cuSeqlens: cum, freqs: freqs) }
        return merger(h)
    }
}

// MARK: - Interleaved 3D MRoPE

final class Qwen4MoERotaryEmbedding {
    let rotaryDim: Int
    private let invFreq, mropeIndices: MLXArray

    init(rotaryDim: Int, base: Float, mropeSection: [Int]?) {
        self.rotaryDim = rotaryDim
        let n = rotaryDim / 2
        invFreq = 1.0 / pow(MLXArray(base), MLXArray(stride(from: 0, to: rotaryDim, by: 2)).asType(.float32) / Float(rotaryDim))
        let sec = (mropeSection?.count == 3 && mropeSection!.reduce(0, +) == n)
            ? mropeSection! : [(n + 2) / 3, (n + 1) / 3, max(0, n - (n + 2) / 3 - (n + 1) / 3)]
        var idx = [Int32](repeating: 0, count: n)
        for (dim, off) in [(1, 1), (2, 2)] {
            for i in stride(from: off, to: min(sec[dim] * 3, n), by: 3) { idx[i] = Int32(dim) }
        }
        mropeIndices = MLXArray(idx).reshaped(1, 1, 1, -1)
    }

    func frequencies(positionIds: MLXArray, dtype: DType) -> (cos: MLXArray, sin: MLXArray) {
        let p3 = positionIds.ndim == 2 ? tiled(positionIds[.newAxis, 0..., 0...], repetitions: [3, 1, 1]) : positionIds
        var f = p3.asType(.float32)[0..., 0..., 0..., .newAxis] * invFreq[.newAxis, .newAxis, .newAxis, 0...]
        f = takeAlong(f, mropeIndices, axis: 0).squeezed(axis: 0)
        let emb = concatenated([f, f], axis: -1)
        return (MLX.cos(emb).asType(dtype), MLX.sin(emb).asType(dtype))
    }

    func apply(to x: MLXArray, cos: MLXArray, sin: MLXArray) -> MLXArray {
        let (c, s) = x.ndim == 4 ? (expandedDimensions(cos, axis: 1), expandedDimensions(sin, axis: 1)) : (cos, sin)
        let xr = x[.ellipsis, ..<rotaryDim]
        let rot = (xr * c) + (qwen4RotateHalf(xr) * s)
        return rotaryDim < x.dim(-1) ? concatenated([rot, x[.ellipsis, rotaryDim...]], axis: -1) : rot
    }

    func apply(to x: MLXArray, positionIds: MLXArray) -> MLXArray {
        let (c, s) = frequencies(positionIds: positionIds, dtype: x.dtype)
        return apply(to: x, cos: c, sin: s)
    }
}

enum Qwen4MoERopeIndex {
    static func compute(
        inputIds: MLXArray, imageGridTHW: [THW]?, videoGridTHW: [THW]?, spatialMergeSize: Int,
        imageTokenId: Int, videoTokenId: Int, visionStartTokenId: Int,
        attentionMask: MLXArray? = nil, positionOffset: Int = 0
    ) -> (positionIds: MLXArray, ropeDeltas: MLXArray) {
        let (batch, seq) = (inputIds.dim(0), inputIds.dim(1))
        func textSpan(_ len: Int, start: Int) -> MLXArray {
            broadcast(MLXArray(0 ..< len).asType(.int32).reshaped(1, len), to: [3, len]) + MLXArray(Int32(start))
        }
        guard inputIds.ndim > 0, (imageGridTHW?.isEmpty == false) || (videoGridTHW?.isEmpty == false) else {
            let p = broadcast(textSpan(seq, start: positionOffset)[0..., .newAxis, 0...], to: [3, batch, seq])
            return (p, MLXArray(Array(repeating: Int32(positionOffset), count: batch)))
        }
        let mask = attentionMask ?? ones(like: inputIds)
        var batchPos: [MLXArray] = [], deltas: [Int32] = [], imgI = 0, vidI = 0
        for b in 0 ..< batch {
            let tokens = `where`(mask[b, 0...] .== 1, inputIds[b, 0...], zeros(like: inputIds[b, 0...]))
                .asType(.int32).asArray(Int32.self).map(Int.init)
            let hasVis = tokens.contains(visionStartTokenId)
            var remI = hasVis ? tokens.filter { $0 == imageTokenId }.count : 0
            var remV = hasVis ? tokens.filter { $0 == videoTokenId }.count : 0
            guard remI > 0 || remV > 0 else {
                batchPos.append(textSpan(seq, start: positionOffset)[0..., .newAxis, 0...])
                deltas.append(Int32(positionOffset)); continue
            }
            var parts: [MLXArray] = [], st = 0
            while remI > 0 || remV > 0 {
                let edI = (remI > 0 ? tokens[st...].firstIndex(of: imageTokenId) : nil) ?? (tokens.count + 1)
                let edV = (remV > 0 ? tokens[st...].firstIndex(of: videoTokenId) : nil) ?? (tokens.count + 1)
                let (t, h, w, ed): (Int, Int, Int, Int)
                if edI < edV {
                    guard let g = imageGridTHW, imgI < g.count else { break }
                    (t, h, w) = g[imgI].values; imgI += 1; ed = edI
                } else {
                    guard let g = videoGridTHW, vidI < g.count else { break }
                    (t, h, w) = g[vidI].values; vidI += 1; ed = edV
                }
                let (gt, gh, gw) = (t, h / spatialMergeSize, w / spatialMergeSize)
                let vc = gt * gh * gw
                if ed == edI { remI = max(0, remI - vc) } else { remV = max(0, remV - vc) }
                let stIdx = parts.last.map { Int($0.max().asType(.int32).item(Int32.self)) + 1 } ?? 0
                if ed > st { parts.append(textSpan(ed - st, start: stIdx)) }
                let tI = broadcast(MLXArray(0 ..< gt).asType(.int32).reshaped(gt, 1), to: [gt, gh * gw]).flattened()
                let hI = broadcast(MLXArray(0 ..< gh).asType(.int32).reshaped(1, gh, 1), to: [gt, gh, gw]).flattened()
                let wI = broadcast(MLXArray(0 ..< gw).asType(.int32).reshaped(1, 1, gw), to: [gt, gh, gw]).flattened()
                parts.append(stacked([tI, hI, wI]) + MLXArray(Int32(ed - st + stIdx)))
                st = ed + vc
            }
            if st < tokens.count {
                parts.append(textSpan(tokens.count - st, start: parts.last.map { Int($0.max().asType(.int32).item(Int32.self)) + 1 } ?? 0))
            }
            var llmPos = concatenated(parts, axis: 1)
            if positionOffset != 0 { llmPos = llmPos + MLXArray(Int32(positionOffset)) }
            let m = broadcast((mask[b, 0...] .== 1)[.newAxis, .newAxis, 0...], to: [3, 1, seq])
            batchPos.append(`where`(m, llmPos[0..., .newAxis, 0...], MLXArray.ones([3, 1, seq], dtype: .int32)))
            deltas.append(llmPos.max().asType(.int32).item(Int32.self) + 1 - Int32(tokens.count))
        }
        return (concatenated(batchPos, axis: 1), MLXArray(deltas))
    }
}

// MARK: - Pure-Swift Chat Template (bypasses swift-jinja `call` keyword bug)

public enum Qwen4MoEChatTemplate {
    enum Segment: Equatable {
        case special(String), text(String)
        var rawText: String { switch self { case .special(let s), .text(let s): s } }
    }

    static let controlTokens = [
        "<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|vision_start|>", "<|vision_end|>",
        "<|image_pad|>", "<|video_pad|>", "<|audio_start|>", "<|audio_pad|>", "<|audio_end|>",
        "<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
    ]

    public static func render(
        messages: [MLXLMCommon.Message], tools: [ToolSpec]? = nil,
        additionalContext: [String: any Sendable]? = nil, addGenerationPrompt: Bool = true
    ) throws -> String {
        try buildSegments(messages: messages, tools: tools, additionalContext: additionalContext, addGenerationPrompt: addGenerationPrompt).map(\.rawText).joined()
    }

    public static func tokenize(
        messages: [MLXLMCommon.Message], tools: [ToolSpec]? = nil,
        additionalContext: [String: any Sendable]? = nil, addGenerationPrompt: Bool = true,
        using tokenizer: any Tokenizer
    ) throws -> [Int] {
        var ids: [Int] = []
        for seg in try buildSegments(messages: messages, tools: tools, additionalContext: additionalContext, addGenerationPrompt: addGenerationPrompt) {
            switch seg {
            case .special(let t): ids += encodeSpecial(t, using: tokenizer)
            case .text(let s) where !s.isEmpty: ids += encodeData(s, using: tokenizer)
            case .text: break
            }
        }
        return ids
    }

    static func encodeSpecial(_ token: String, using tokenizer: any Tokenizer) -> [Int] {
        if let id = tokenizer.convertTokenToId(token), id != tokenizer.unknownTokenId { return [id] }
        return tokenizer.encode(text: token, addSpecialTokens: false)
    }

    static func encodeData(_ text: String, using tokenizer: any Tokenizer) -> [Int] {
        var out: [Int] = [], cur = text.startIndex
        while cur < text.endIndex {
            guard let m = controlTokens.compactMap({ text.range(of: $0, range: cur ..< text.endIndex) }).min(by: { $0.lowerBound < $1.lowerBound }) else {
                out += tokenizer.encode(text: String(text[cur...]), addSpecialTokens: false); break
            }
            if m.lowerBound > cur { out += tokenizer.encode(text: String(text[cur ..< m.lowerBound]), addSpecialTokens: false) }
            let next = text.index(after: m.lowerBound)
            out += tokenizer.encode(text: "<", addSpecialTokens: false)
            out += tokenizer.encode(text: String(text[next ..< m.upperBound]), addSpecialTokens: false)
            cur = m.upperBound
        }
        return out
    }

    static func replacePaddingTokens(
        in tokens: [Int], frames: [THW], paddingToken: String, mergeSize: Int, tokenizer: any Tokenizer
    ) throws -> [Int] {
        let (st, pad, en) = (encodeSpecial("<|vision_start|>", using: tokenizer), encodeSpecial(paddingToken, using: tokenizer), encodeSpecial("<|vision_end|>", using: tokenizer))
        let ranges = tokens.ranges(of: st + pad + en)
        guard ranges.count == frames.count else { throw VLMError.processing("Placeholder count (\(ranges.count)) != frame count (\(frames.count))") }
        let area = mergeSize * mergeSize
        var out: [Int] = [], cur = tokens.startIndex
        for (r, f) in zip(ranges, frames) {
            out += tokens[cur ..< r.lowerBound]; out += st
            for _ in 0 ..< (f.product / area) { out += pad }
            out += en; cur = r.upperBound
        }
        if cur < tokens.endIndex { out += tokens[cur...] }
        return out
    }

    static func buildSegments(
        messages: [MLXLMCommon.Message], tools: [ToolSpec]? = nil,
        additionalContext: [String: any Sendable]? = nil, addGenerationPrompt: Bool = true
    ) throws -> [Segment] {
        let enableThinking = try optBool(additionalContext?["enable_thinking"], "enable_thinking")
        let reqEffort: String?
        if let raw = additionalContext?["reasoning_effort"], !(raw is NSNull) {
            guard let s = raw as? String, ["xhigh", "high", "low", "off"].contains(s) else {
                throw Qwen4MoEVisionError.invalidChatTemplateInput("Unexpected reasoning effort \(raw).")
            }
            reqEffort = s
        } else { reqEffort = nil }

        let effort: String
        switch enableThinking {
        case nil: effort = reqEffort ?? "high"
        case true:
            guard reqEffort != "off" else { throw Qwen4MoEVisionError.invalidChatTemplateInput("Conflicting thinking settings.") }
            effort = reqEffort ?? "high"
        case false:
            guard reqEffort == nil || reqEffort == "off" else { throw Qwen4MoEVisionError.invalidChatTemplateInput("Conflicting thinking settings.") }
            effort = "off"
        }
        let preserve = try optBool(additionalContext?["preserve_thinking"], "preserve_thinking") ?? true

        var segs: [Segment] = [.special("<|im_start|>"), .text("system\nReasoning effort is set to \(effort).")]
        if let tools, !tools.isEmpty { segs.append(.text("\n\n")); appendTools(tools, to: &segs) }
        segs += [.special("<|im_end|>"), .text("\n")]

        let ordered = reorderToolResults(messages)
        let lastUser = preserve ? -1 : (ordered.lastIndex { ($0["role"] as? String) == "user" } ?? -1)

        for (idx, msg) in ordered.enumerated() {
            let rawRole = msg["role"] as? String
            switch rawRole == "developer" ? "system" : rawRole {
            case let role? where role == "system" || role == "user":
                segs += [.special("<|im_start|>"), .text("\(role)\n")]
                try appendContent(msg["content"], to: &segs)
                segs += [.special("<|im_end|>"), .text("\n")]
            case "assistant":
                let rawR = (!preserve && idx < lastUser) ? nil : (msg["reasoning_content"] ?? msg["reasoning"])
                let reasoning = rawR.map { renderReasoning($0).trimmingCharacters(in: .whitespacesAndNewlines) } ?? ""
                var body: [Segment] = []
                try appendContent(msg["content"], to: &body)
                trimBoundary(&body)
                segs += [.special("<|im_start|>"), .text("assistant\n"), .special("<think>")]
                if !reasoning.isEmpty { segs.append(.text(reasoning)) }
                segs.append(.special("</think>"))
                segs += body
                if let calls = asDictArray(msg["tool_calls"]), !calls.isEmpty { try appendToolCalls(calls, to: &segs) }
                segs += [.special("<|im_end|>"), .text("\n")]
            case "tool":
                segs += [.special("<|im_start|>"), .text("tool\n")]
                try appendContent(msg["content"], to: &segs)
                segs += [.text("\n"), .special("<|im_end|>"), .text("\n")]
            default:
                throw Qwen4MoEVisionError.invalidChatTemplateInput("Unexpected message role \(rawRole ?? "nil").")
            }
        }
        if addGenerationPrompt {
            segs += [.special("<|im_start|>"), .text("assistant\n"), .special("<think>")]
            if effort == "off" { segs.append(.special("</think>")) }
        }
        return segs
    }

    private static func optBool(_ raw: Any?, _ name: String) throws -> Bool? {
        guard let raw, !(raw is NSNull) else { return nil }
        if let b = raw as? Bool { return b }
        if let n = raw as? NSNumber, CFGetTypeID(n) == CFBooleanGetTypeID() { return n.boolValue }
        throw Qwen4MoEVisionError.invalidChatTemplateInput("Unexpected \(name) \(raw).")
    }

    private static func appendContent(_ content: Any?, to segs: inout [Segment]) throws {
        guard let content, !(content is NSNull) else { return }
        if let s = content as? String { if !s.isEmpty { segs.append(.text(s)) }; return }
        guard let items = content as? [Any] else { segs.append(.text(toJSON(content))); return }
        for item in items {
            if let s = item as? String { if !s.isEmpty { segs.append(.text(s)) }; continue }
            guard let d = asDict(item) else { throw Qwen4MoEVisionError.invalidChatTemplateInput("Bad content part.") }
            switch d["type"] as? String {
            case "text": if let t = d["text"] as? String, !t.isEmpty { segs.append(.text(t)) }
            case "image", "image_url": segs += [.special("<|vision_start|>"), .special("<|image_pad|>"), .special("<|vision_end|>")]
            case "video", "video_url": segs += [.special("<|vision_start|>"), .special("<|video_pad|>"), .special("<|vision_end|>")]
            case "audio", "audio_url": segs += [.special("<|audio_start|>"), .special("<|audio_pad|>"), .special("<|audio_end|>")]
            default: throw Qwen4MoEVisionError.invalidChatTemplateInput("Unexpected part type \(d["type"] ?? "nil").")
            }
        }
    }

    private static func renderReasoning(_ v: Any) -> String {
        if v is NSNull { return "" }
        if let s = v as? String { return s }
        if let items = v as? [Any] {
            return items.map {
                if let s = $0 as? String { return s }
                if let d = asDict($0), d["type"] == nil || (d["type"] as? String) == "text" { return (d["text"] as? String) ?? "" }
                return toJSON($0)
            }.joined()
        }
        return toJSON(v)
    }

    private static func appendTools(_ tools: [ToolSpec], to segs: inout [Segment]) {
        segs.append(.text("# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"))
        for t in tools {
            let norm: [String: Any] = (t["type"] as? String) == "function" && t["function"] != nil ? t : ["type": "function", "function": t["function"] ?? t]
            segs.append(.text(toJSON(norm) + "\n"))
        }
        segs += [
            .text("</tools>\n\nIf you choose to call a function, use exactly this format:\n"),
            .special("<tool_call>"),
            .text("\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n"),
            .special("</tool_call>"),
        ]
    }

    private static func appendToolCalls(_ calls: [[String: Any]], to segs: inout [Segment]) throws {
        for c in calls {
            let fn = asDict(c["function"])
            let name = (fn?["name"] as? String) ?? (c["name"] as? String) ?? ""
            let args = fn != nil ? fn?["arguments"] : c["arguments"]
            segs += [.special("<tool_call>"), .text("\n<function=\(name)>\n")]
            if let dict = asDict(args) {
                for k in dict.keys.sorted() {
                    let v = dict[k]!
                    segs.append(.text("<parameter=\(k)>\n\((v as? String) ?? toJSON(v))\n</parameter>\n"))
                }
            } else if let args, !(args is NSNull), (args as? String)?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty != true {
                throw Qwen4MoEVisionError.invalidChatTemplateInput("Unexpected argument types. Expected dict.")
            }
            segs += [.text("</function>\n"), .special("</tool_call>")]
        }
    }

    private static func reorderToolResults(_ messages: [MLXLMCommon.Message]) -> [MLXLMCommon.Message] {
        var result: [MLXLMCommon.Message] = [], callIds: [String] = []
        var pending: [(Int?, MLXLMCommon.Message)] = [], unresolved = false
        func flush() {
            if !unresolved { pending.sort { ($0.0 ?? .max) < ($1.0 ?? .max) } }
            result += pending.map(\.1); pending.removeAll(); unresolved = false
        }
        for msg in messages {
            guard (msg["role"] as? String) == "tool" else {
                flush()
                if (msg["role"] as? String) == "assistant" {
                    callIds = (asDictArray(msg["tool_calls"]) ?? []).compactMap { ($0["id"] is NSNull) ? nil : $0["id"].map { String(describing: $0) } }
                }
                result.append(msg); continue
            }
            if let items = msg["content"] as? [Any], items.contains(where: { !($0 is String) && (asDict($0)?["type"] as? String) != "text" }) { unresolved = true }
            else if let c = msg["content"], !(c is NSNull), !(c is String), !(c is [Any]) { unresolved = true }
            let cid = msg["tool_call_id"].flatMap { $0 is NSNull ? nil : String(describing: $0) }
            let pos = cid.flatMap { callIds.firstIndex(of: $0) }
            if pos == nil { unresolved = true }
            pending.append((pos, msg))
        }
        flush(); return result
    }

    private static func trimBoundary(_ segs: inout [Segment]) {
        while case .text(let s) = segs.first {
            let t = String(s.drop(while: \.isWhitespace))
            if t.isEmpty { segs.removeFirst() } else { segs[0] = .text(t); break }
        }
        while case .text(let s) = segs.last {
            var e = s.endIndex
            while e > s.startIndex, s[s.index(before: e)].isWhitespace { e = s.index(before: e) }
            let t = String(s[..<e])
            if t.isEmpty { segs.removeLast() } else { segs[segs.count - 1] = .text(t); break }
        }
    }

    private static func asDict(_ v: Any?) -> [String: Any]? { (v as? [String: Any]) ?? (v as? [String: String]) ?? (v as? [String: any Sendable]) }
    private static func asDictArray(_ v: Any?) -> [[String: Any]]? {
        if let a = v as? [[String: Any]] { return a }
        if let a = v as? [[String: any Sendable]] { return a }
        if let a = v as? [Any] { let m = a.compactMap(asDict); return m.count == a.count ? m : nil }
        return nil
    }
    private static func toJSON(_ v: Any) -> String {
        if JSONSerialization.isValidJSONObject(v),
           let d = try? JSONSerialization.data(withJSONObject: v, options: [.sortedKeys, .withoutEscapingSlashes]),
           let s = String(data: d, encoding: .utf8) { return s }
        if let s = v as? String, let d = try? JSONEncoder().encode(s), let e = String(data: d, encoding: .utf8) { return e }
        return String(describing: v)
    }
}

// MARK: - Processor Configuration, Resolver & Processor

public struct Qwen4MoEProcessorConfiguration: Codable, Sendable {
    private struct SizeBudget: Decodable {
        let maxPixels, minPixels, longestEdge, shortestEdge: Int?
        enum CodingKeys: String, CodingKey {
            case maxPixels = "max_pixels", minPixels = "min_pixels", longestEdge = "longest_edge", shortestEdge = "shortest_edge"
        }
    }

    public let imageMean, imageStd: [CGFloat]
    public let minPixels, maxPixels, mergeSize, patchSize, temporalPatchSize: Int
    public let imageProcessorType: String

    enum CodingKeys: String, CodingKey {
        case imageMean = "image_mean", imageStd = "image_std", minPixels = "min_pixels", maxPixels = "max_pixels"
        case size, mergeSize = "merge_size", patchSize = "patch_size", temporalPatchSize = "temporal_patch_size"
        case imageProcessorType = "image_processor_type"
    }

    public init(
        imageMean: [CGFloat] = [0.5, 0.5, 0.5], imageStd: [CGFloat] = [0.5, 0.5, 0.5],
        minPixels: Int = 65_536, maxPixels: Int = 16_777_216, mergeSize: Int = 2,
        patchSize: Int = 16, temporalPatchSize: Int = 2, imageProcessorType: String = "Qwen2VLImageProcessorFast"
    ) {
        self.imageMean = imageMean; self.imageStd = imageStd; self.minPixels = minPixels; self.maxPixels = maxPixels
        self.mergeSize = mergeSize; self.patchSize = patchSize; self.temporalPatchSize = temporalPatchSize
        self.imageProcessorType = imageProcessorType
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let m = try c.decodeIfPresent([CGFloat].self, forKey: .imageMean)
        let s = try c.decodeIfPresent([CGFloat].self, forKey: .imageStd)
        let sz = try c.decodeIfPresent(SizeBudget.self, forKey: .size)
        self.init(
            imageMean: (m?.count == 3 ? m : nil) ?? [0.5, 0.5, 0.5], imageStd: (s?.count == 3 ? s : nil) ?? [0.5, 0.5, 0.5],
            minPixels: try c.decodeIfPresent(Int.self, forKey: .minPixels) ?? sz?.minPixels ?? sz?.shortestEdge ?? 65_536,
            maxPixels: try c.decodeIfPresent(Int.self, forKey: .maxPixels) ?? sz?.maxPixels ?? sz?.longestEdge ?? 16_777_216,
            mergeSize: try c.decodeIfPresent(Int.self, forKey: .mergeSize) ?? 2,
            patchSize: try c.decodeIfPresent(Int.self, forKey: .patchSize) ?? 16,
            temporalPatchSize: try c.decodeIfPresent(Int.self, forKey: .temporalPatchSize) ?? 2,
            imageProcessorType: try c.decodeIfPresent(String.self, forKey: .imageProcessorType) ?? "Qwen2VLImageProcessorFast")
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(imageMean, forKey: .imageMean); try c.encode(imageStd, forKey: .imageStd)
        try c.encode(minPixels, forKey: .minPixels); try c.encode(maxPixels, forKey: .maxPixels)
        try c.encode(mergeSize, forKey: .mergeSize); try c.encode(patchSize, forKey: .patchSize)
        try c.encode(temporalPatchSize, forKey: .temporalPatchSize); try c.encode(imageProcessorType, forKey: .imageProcessorType)
    }

    func makeQwen3VLConfig() throws -> Qwen3VLProcessorConfiguration {
        try JSONDecoder().decode(Qwen3VLProcessorConfiguration.self, from: JSONEncoder().encode(self))
    }
}

public struct Qwen4MoEProcessorLoadingResolver: VLMProcessorLoadingResolver {
    public static let modelTypes: Set<String> = Set(Qwen4MoE.modelTypes)
    public init() {}

    public func fallbackProcessorConfiguration(for context: VLMProcessorLoadingContext) throws -> VLMProcessorConfiguration? {
        guard Self.modelTypes.contains(context.modelType) else { return nil }
        let m = try? JSONDecoder.json5().decode(Qwen4MoEConfiguration.self, from: context.configurationData)
        let cfg = Qwen4MoEProcessorConfiguration(
            mergeSize: m?.vision?.spatialMergeSize ?? 2, patchSize: m?.vision?.patchSize ?? 16,
            temporalPatchSize: m?.vision?.temporalPatchSize ?? 2)
        return VLMProcessorConfiguration(data: try JSONEncoder().encode(cfg), processorType: "Qwen4MoEProcessor")
    }

    public func processorType(for context: VLMProcessorLoadingContext, declaredProcessorType: String?) throws -> String? {
        Self.modelTypes.contains(context.modelType) ? "Qwen4MoEProcessor" : nil
    }
}

public struct Qwen4MoEProcessor: UserInputProcessor {
    private let config: Qwen4MoEProcessorConfiguration
    private let tokenizer: any Tokenizer
    public init(_ config: Qwen4MoEProcessorConfiguration, tokenizer: any Tokenizer) { self.config = config; self.tokenizer = tokenizer }

    public func prepare(input: UserInput) async throws -> LMInput {
        let messages = Qwen3VLMessageGenerator().generate(from: input)
        var tokens = try Qwen4MoEChatTemplate.tokenize(
            messages: messages, tools: input.tools, additionalContext: input.additionalContext,
            addGenerationPrompt: true, using: tokenizer)
        if input.images.isEmpty, input.videos.isEmpty {
            return LMInput(tokens: MLXArray(tokens).expandedDimensions(axis: 0))
        }
        let q3 = Qwen3VLProcessor(try config.makeQwen3VLConfig(), tokenizer: tokenizer)
        var processedImage: LMInput.ProcessedImage?
        if !input.images.isEmpty {
            let frames = try input.images.map { try q3.preprocess(images: [$0.asCIImage()], processing: input.processing) }
            processedImage = .init(pixels: concatenated(frames.map(\.0)), frames: frames.map(\.1))
            tokens = try Qwen4MoEChatTemplate.replacePaddingTokens(
                in: tokens, frames: frames.map(\.1), paddingToken: "<|image_pad|>", mergeSize: config.mergeSize, tokenizer: tokenizer)
        }
        var processedVideo: LMInput.ProcessedVideo?
        if !input.videos.isEmpty {
            var vFrames: [(MLXArray, THW)] = []
            for video in input.videos {
                var raw: [CIImage] = []
                _ = try await MediaProcessing.asProcessedSequence(video, processing: input.processing.video, targetFPS: { _ in 2.0 }) {
                    raw.append(try $0.image.asCIImage()); return $0
                }
                vFrames.append(try q3.preprocess(images: raw, processing: input.processing))
            }
            processedVideo = .init(pixels: concatenated(vFrames.map(\.0)), frames: vFrames.map(\.1))
            tokens = try Qwen4MoEChatTemplate.replacePaddingTokens(
                in: tokens, frames: vFrames.map(\.1), paddingToken: "<|video_pad|>", mergeSize: config.mergeSize, tokenizer: tokenizer)
        }
        let arr = MLXArray(tokens).expandedDimensions(axis: 0)
        return LMInput(text: .init(tokens: arr, mask: ones(like: arr).asType(.int8)), image: processedImage, video: processedVideo)
    }
}
