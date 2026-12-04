// Port of Apple's mlx-swift-lm Qwen4Exp.swift (Qwen4-35B-A3B / qwen4_moe / qwen4_exp),
// adapted to mlx-swift-lm 3.33.0 with direct SSD expert & PLE n-gram streaming.

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXVLM

private let qwen4RopeDeltasKey = LMOutput.Key<MLXArray>("qwen4.ropeDeltas")

// MARK: - Configuration

public struct Qwen4MoEConfiguration: Codable, Sendable {
    public var modelType: String
    public var text: Qwen4MoETextConfiguration
    public var vision: Qwen4MoEVisionConfiguration?
    public var imageTokenId: Int
    public var videoTokenId: Int
    public var visionStartTokenId: Int
    public var visionEndTokenId: Int

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case text = "text_config"
        case vision = "vision_config"
        case imageTokenId = "image_token_id"
        case videoTokenId = "video_token_id"
        case visionStartTokenId = "vision_start_token_id"
        case visionEndTokenId = "vision_end_token_id"
    }

    private struct AnyCodingKey: CodingKey {
        var stringValue: String
        var intValue: Int?
        init?(stringValue: String) { self.stringValue = stringValue }
        init?(intValue: Int) {
            self.intValue = intValue
            self.stringValue = "\(intValue)"
        }
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.modelType =
            try container.decodeIfPresent(String.self, forKey: .modelType) ?? "qwen4_moe"
        if container.contains(.text) {
            self.text = try container.decode(Qwen4MoETextConfiguration.self, forKey: .text)
        } else {
            self.text = try Qwen4MoETextConfiguration(from: decoder)
        }
        if container.contains(.vision),
           let nested = try? container.nestedContainer(keyedBy: AnyCodingKey.self, forKey: .vision),
           !nested.allKeys.isEmpty
        {
            self.vision = try container.decode(Qwen4MoEVisionConfiguration.self, forKey: .vision)
        } else {
            self.vision = nil
        }
        self.imageTokenId = try container.decodeIfPresent(Int.self, forKey: .imageTokenId) ?? 248_056
        self.videoTokenId = try container.decodeIfPresent(Int.self, forKey: .videoTokenId) ?? 248_057
        self.visionStartTokenId =
            try container.decodeIfPresent(Int.self, forKey: .visionStartTokenId) ?? 248_053
        self.visionEndTokenId =
            try container.decodeIfPresent(Int.self, forKey: .visionEndTokenId) ?? 248_054
    }
}

public struct Qwen4MoETextConfiguration: Codable, Sendable {
    public var hiddenSize: Int
    public var hiddenLayers: Int
    public var attentionHeads: Int
    public var kvHeads: Int
    public var headDim: Int
    public var vocabularySize: Int
    public var rmsNormEps: Float
    public var ropeParameters: [String: StringOrNumber]
    public var eosTokenIds: StringOrNumber
    public var numExperts: Int
    public var numExpertsPerTok: Int
    public var moeIntermediateSize: Int
    public var sharedExpertIntermediateSize: Int
    public var linearNumKeyHeads: Int
    public var linearNumValueHeads: Int
    public var linearKeyHeadDim: Int
    public var linearValueHeadDim: Int
    public var linearConvKernelDim: Int
    public var hcCount: Int
    public var hcLowrank: Int
    public var indexerHeads: Int
    public var indexerKVHeads: Int
    public var indexerHeadDim: Int
    public var indexerBudget: Int
    public var indexerCompressRatio: Int
    public var ngramSize: Int
    public var headsPerNgram: Int
    public var ngramVocabSizeBase: Int
    public var pleEmbedDim: Int
    public var pleLayerIds: [Int]
    public var pleConvKernelSize: Int
    public var seed: Int
    public var layerTypes: [String]
    public var fullAttentionInterval: Int
    public var outputGateType: String
    public var hiddenAct: String
    public var tieWordEmbeddings: Bool

    // Derived from `rope_parameters` and `eos_token_id`.
    public var ropeTheta: Float = 0
    public var partialRotaryFactor: Float = 1
    public var mropeSection: [Int]?
    public var eosTokenId: Int = 0

    enum CodingKeys: String, CodingKey {
        case hiddenSize = "hidden_size"
        case hiddenLayers = "num_hidden_layers"
        case attentionHeads = "num_attention_heads"
        case kvHeads = "num_key_value_heads"
        case headDim = "head_dim"
        case vocabularySize = "vocab_size"
        case rmsNormEps = "rms_norm_eps"
        case ropeParameters = "rope_parameters"
        case eosTokenIds = "eos_token_id"
        case numExperts = "num_experts"
        case numExpertsPerTok = "num_experts_per_tok"
        case moeIntermediateSize = "moe_intermediate_size"
        case sharedExpertIntermediateSize = "shared_expert_intermediate_size"
        case linearNumKeyHeads = "linear_num_key_heads"
        case linearNumValueHeads = "linear_num_value_heads"
        case linearKeyHeadDim = "linear_key_head_dim"
        case linearValueHeadDim = "linear_value_head_dim"
        case linearConvKernelDim = "linear_conv_kernel_dim"
        case hcCount = "hc_count"
        case hcLowrank = "hc_lowrank"
        case indexerHeads = "indexer_n_heads"
        case indexerKVHeads = "indexer_kv_heads"
        case indexerHeadDim = "indexer_head_dim"
        case indexerBudget = "indexer_budget"
        case indexerCompressRatio = "indexer_compress_ratio"
        case ngramSize = "ngram_size"
        case headsPerNgram = "heads_per_ngram"
        case ngramVocabSizeBase = "ngram_vocab_size_base"
        case pleEmbedDim = "ple_embed_dim"
        case pleLayerIds = "ple_layer_ids"
        case pleConvKernelSize = "ple_conv_kernel_size"
        case seed
        case layerTypes = "layer_types"
        case fullAttentionInterval = "full_attention_interval"
        case outputGateType = "output_gate_type"
        case hiddenAct = "hidden_act"
        case tieWordEmbeddings = "tie_word_embeddings"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        hiddenSize = try c.decode(Int.self, forKey: .hiddenSize)
        hiddenLayers = try c.decode(Int.self, forKey: .hiddenLayers)
        attentionHeads = try c.decode(Int.self, forKey: .attentionHeads)
        kvHeads = try c.decode(Int.self, forKey: .kvHeads)
        headDim = try c.decode(Int.self, forKey: .headDim)
        vocabularySize = try c.decode(Int.self, forKey: .vocabularySize)
        rmsNormEps = try c.decode(Float.self, forKey: .rmsNormEps)
        ropeParameters = try c.decode([String: StringOrNumber].self, forKey: .ropeParameters)
        eosTokenIds = try c.decode(StringOrNumber.self, forKey: .eosTokenIds)
        numExperts = try c.decode(Int.self, forKey: .numExperts)
        numExpertsPerTok = try c.decode(Int.self, forKey: .numExpertsPerTok)
        moeIntermediateSize = try c.decode(Int.self, forKey: .moeIntermediateSize)
        sharedExpertIntermediateSize = try c.decode(
            Int.self, forKey: .sharedExpertIntermediateSize)
        linearNumKeyHeads = try c.decode(Int.self, forKey: .linearNumKeyHeads)
        linearNumValueHeads = try c.decode(Int.self, forKey: .linearNumValueHeads)
        linearKeyHeadDim = try c.decode(Int.self, forKey: .linearKeyHeadDim)
        linearValueHeadDim = try c.decode(Int.self, forKey: .linearValueHeadDim)
        linearConvKernelDim = try c.decode(Int.self, forKey: .linearConvKernelDim)
        hcCount = try c.decode(Int.self, forKey: .hcCount)
        hcLowrank = try c.decode(Int.self, forKey: .hcLowrank)
        indexerHeads = try c.decode(Int.self, forKey: .indexerHeads)
        indexerKVHeads = try c.decode(Int.self, forKey: .indexerKVHeads)
        indexerHeadDim = try c.decode(Int.self, forKey: .indexerHeadDim)
        indexerBudget = try c.decode(Int.self, forKey: .indexerBudget)
        indexerCompressRatio = try c.decode(Int.self, forKey: .indexerCompressRatio)
        ngramSize = try c.decode(Int.self, forKey: .ngramSize)
        headsPerNgram = try c.decode(Int.self, forKey: .headsPerNgram)
        ngramVocabSizeBase = try c.decode(Int.self, forKey: .ngramVocabSizeBase)
        pleEmbedDim = try c.decode(Int.self, forKey: .pleEmbedDim)
        pleLayerIds = try c.decode([Int].self, forKey: .pleLayerIds)
        pleConvKernelSize = try c.decodeIfPresent(Int.self, forKey: .pleConvKernelSize) ?? 4
        seed = try c.decodeIfPresent(Int.self, forKey: .seed) ?? 1234
        fullAttentionInterval =
            try c.decodeIfPresent(Int.self, forKey: .fullAttentionInterval) ?? 4
        hiddenAct = try c.decodeIfPresent(String.self, forKey: .hiddenAct) ?? "silu"
        outputGateType = try c.decodeIfPresent(String.self, forKey: .outputGateType) ?? hiddenAct
        tieWordEmbeddings = try c.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings) ?? false

        let rawLayerTypes = try c.decodeIfPresent([String].self, forKey: .layerTypes) ?? []
        if rawLayerTypes.isEmpty {
            let interval = fullAttentionInterval
            guard interval > 0 else {
                throw DecodingError.dataCorruptedError(
                    forKey: .fullAttentionInterval, in: c,
                    debugDescription: "full_attention_interval must be positive")
            }
            layerTypes = (0 ..< hiddenLayers).map {
                ($0 + 1) % interval == 0 ? "full_attention" : "linear_attention"
            }
        } else {
            // mlx-lm PR #2140: normalize `"indexed_attention"` to `"full_attention"`.
            layerTypes = rawLayerTypes.map { $0 == "indexed_attention" ? "full_attention" : $0 }
        }

        guard let theta = ropeParameters["rope_theta"]?.asFloat() else {
            throw DecodingError.dataCorruptedError(
                forKey: .ropeParameters, in: c,
                debugDescription: "rope_parameters needs a numeric rope_theta")
        }
        ropeTheta = theta
        partialRotaryFactor = ropeParameters["partial_rotary_factor"]?.asFloat() ?? 1
        mropeSection = ropeParameters["mrope_section"]?.asInts()

        switch eosTokenIds {
        case .int(let id):
            eosTokenId = id
        case .ints(let ids) where !ids.isEmpty:
            eosTokenId = ids[0]
        default:
            throw DecodingError.dataCorruptedError(
                forKey: .eosTokenIds, in: c,
                debugDescription: "eos_token_id must be an integer or a nonempty integer list")
        }
    }
}

extension Qwen4MoEConfiguration: ModelConfigurationValidating {
    public func validateModelConfiguration() throws {
        let args = text
        func invalid(_ message: String) -> ModelFactoryError {
            .invalidConfiguration("qwen4_moe: \(message)")
        }
        guard args.layerTypes.count == args.hiddenLayers else {
            throw invalid(
                "layer_types has \(args.layerTypes.count) entries for \(args.hiddenLayers) layers")
        }
        let kinds = Set(args.layerTypes)
        guard kinds == ["linear_attention", "full_attention"] else {
            throw invalid(
                "layer_types must mix linear_attention and full_attention layers, got \(kinds.sorted())"
            )
        }
        // The PLE state lives in the linear-attention layer cache.
        for id in args.pleLayerIds {
            guard (1 ... args.hiddenLayers).contains(id),
                  args.layerTypes[id - 1] == "linear_attention"
            else {
                throw invalid("ple_layer_ids entry \(id) is not a linear_attention layer (1-based)")
            }
        }
        guard args.indexerKVHeads == 1 else {
            throw invalid("indexer_kv_heads must be 1, got \(args.indexerKVHeads)")
        }
        guard args.indexerCompressRatio > 0, args.indexerBudget >= args.indexerCompressRatio else {
            throw invalid("indexer_budget must hold at least one indexer_compress_ratio block")
        }
        guard args.ngramSize >= 2, args.headsPerNgram > 0 else {
            throw invalid("ngram_size must be at least 2 and heads_per_ngram positive")
        }
        let ngramHeads = (args.ngramSize - 1) * args.headsPerNgram
        guard args.pleEmbedDim % ngramHeads == 0 else {
            throw invalid("ple_embed_dim must divide into \(ngramHeads) n-gram heads")
        }
    }
}

// MARK: - Local 3.33.0 helpers

private let qwen4SwiGLUCompiled: @Sendable (MLXArray, MLXArray) -> MLXArray = compile(
    shapeless: true
) { gate, up in
    silu(gate) * up
}

func qwen4SwiGLU(_ gate: MLXArray, _ up: MLXArray) -> MLXArray {
    qwen4SwiGLUCompiled(gate, up)
}

private let qwen4SigmoidGateMulCompiled: @Sendable (MLXArray, MLXArray) -> MLXArray = compile(
    shapeless: true
) { out, gate in
    (out * sigmoid(gate.asType(.float32))).asType(out.dtype)
}

private let qwen4SiLUGateMulCompiled: @Sendable (MLXArray, MLXArray) -> MLXArray = compile(
    shapeless: true
) { out, gate in
    (out * silu(gate.asType(.float32))).asType(out.dtype)
}

private let qwen4MixWeightedMeanCompiled: @Sendable (MLXArray, MLXArray) -> MLXArray = compile(
    shapeless: true
) { up, normed in
    (sigmoid(up) * normed).mean(axis: -2)
}

private let qwen4DoubleSigmoidCompiled: @Sendable (MLXArray) -> MLXArray = compile(
    shapeless: true
) { x in
    2 * sigmoid(x)
}

private let qwen4InjectResidualCompiled: @Sendable (MLXArray, MLXArray, MLXArray) -> MLXArray = compile(
    shapeless: true
) { hyperReshaped, xExpanded, injectExpanded in
    hyperReshaped + xExpanded * injectExpanded
}

private func filterTiedLMHeadWeights(
    from weights: [String: MLXArray], tiedWordEmbeddings: Bool
) -> [String: MLXArray] {
    guard tiedWordEmbeddings else { return weights }
    return weights.filter { key, _ in
        !key.split(separator: ".").contains("lm_head")
    }
}

// MARK: - Norms

/// RMSNorm, optionally per `groupSize` slice; `weight` holds the folded `1 + w`.
private final class Qwen4MoERMSNorm: Module, UnaryLayer {
    let weight: MLXArray
    let eps: Float
    let groupSize: Int?

    init(dimensions: Int, groupSize: Int? = nil, eps: Float) {
        self.weight = MLXArray.ones([dimensions])
        self.eps = eps
        self.groupSize = groupSize
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        guard let groupSize else {
            return MLXFast.rmsNorm(x, weight: weight, eps: eps)
        }
        let shape = x.shape
        let grouped = x.reshaped(Array(shape.dropLast()) + [-1, groupSize])
        return MLXFast.rmsNorm(grouped, weight: .mlxNone, eps: eps).reshaped(shape) * weight
    }
}

/// Gated RMSNorm; the checkpoint stores `weight` as is.
private final class Qwen4MoERMSNormGated: Module {
    let weight: MLXArray
    let eps: Float
    let sigmoidGate: Bool

    init(dimensions: Int, activation: String, eps: Float) {
        self.weight = MLXArray.ones([dimensions])
        self.eps = eps
        self.sigmoidGate = activation == "sigmoid"
        super.init()
    }

    func callAsFunction(_ x: MLXArray, gate: MLXArray) -> MLXArray {
        let out = MLXFast.rmsNorm(x, weight: weight, eps: eps)
        let gated = sigmoidGate
            ? qwen4SigmoidGateMulCompiled(out, gate)
            : qwen4SiLUGateMulCompiled(out, gate)
        return gated.dtype == x.dtype ? gated : gated.asType(x.dtype)
    }
}

// MARK: - QSA sparse attention

/// The raw indexer keys of one attention layer, and the pooled keys of their complete blocks.
///
/// Cache policy skips it: KV quantization and capacity would break the block indices.
/// The pooled blocks are not saved: they are rebuilt from the raw keys.
private final class Qwen4MoEIndexerKeyCache: BaseKVCache, AuxiliaryKVCache {
    override class var serializedClassName: String? { "MLXChat.Qwen4MoEIndexerKeyCache" }

    private static let registration: Void = {
        try! registerKVCacheType(Qwen4MoEIndexerKeyCache.self)
    }()

    static func register() {
        _ = registration
    }

    override class func restore(state: [MLXArray], metaState: [String]) throws -> any KVCache {
        guard metaState == [""], state.count <= 2 else {
            throw CorruptState()
        }
        let cache = Qwen4MoEIndexerKeyCache()
        if !state.isEmpty {
            cache.state = state
        }
        return cache
    }

    private struct CorruptState: LocalizedError {
        var errorDescription: String? {
            "Corrupt prompt cache: Qwen4MoEIndexerKeyCache holds at most two arrays."
        }
    }

    private var keys: MLXArray?
    private var storedPositionIds: MLXArray?
    private var pooled: MLXArray?
    private var pooledCount = 0
    private var pooledRatio = 1
    private let step = 256

    override init() {
        Self.register()
        super.init()
    }

    private func reserve(_ buffer: MLXArray?, used: Int, for new: MLXArray) -> MLXArray {
        if let buffer, used + new.dim(1) <= buffer.dim(1) {
            return buffer
        }
        let steps = (step + new.dim(1) - 1) / step
        let grown = MLXArray.zeros([new.dim(0), steps * step, new.dim(2)], dtype: new.dtype)
        guard var current = buffer else {
            return grown
        }
        if used % step != 0 {
            current = current[0..., ..<used, 0...]
        }
        return concatenated([current, grown], axis: 1)
    }

    private func reservePositions(_ buffer: MLXArray?, used: Int, for new: MLXArray) -> MLXArray {
        if let buffer, used + new.dim(2) <= buffer.dim(2) {
            return buffer
        }
        let steps = (step + new.dim(2) - 1) / step
        let grown = MLXArray.zeros([3, new.dim(1), steps * step], dtype: .int32)
        guard var current = buffer else {
            return grown
        }
        if used % step != 0 {
            current = current[0..., 0..., ..<used]
        }
        return concatenated([current, grown], axis: 2)
    }

    /// Append `newKeys` `[B, S, D]` (and optional 3D `positionIds` `[3, B, S]`) and return all keys so far.
    func append(_ newKeys: MLXArray, positionIds: MLXArray? = nil) -> MLXArray {
        let previous = offset
        keys = reserve(keys, used: previous, for: newKeys)
        offset += newKeys.dim(1)
        keys![0..., previous ..< offset, 0...] = newKeys

        if let positionIds {
            let pos3D =
                positionIds.ndim == 2
                ? tiled(positionIds[.newAxis, 0..., 0...], repetitions: [3, 1, 1]).asType(.int32)
                : positionIds.asType(.int32)
            if storedPositionIds == nil && previous > 0 {
                let backfill = broadcast(
                    MLXArray(Int32(0) ..< Int32(previous))[.newAxis, .newAxis, 0...],
                    to: [3, pos3D.dim(1), previous])
                storedPositionIds = reservePositions(nil, used: 0, for: backfill)
                storedPositionIds![0..., 0..., ..<previous] = backfill
            }
            storedPositionIds = reservePositions(storedPositionIds, used: previous, for: pos3D)
            storedPositionIds![0..., 0..., previous ..< offset] = pos3D
        } else if storedPositionIds != nil {
            let seqLen = newKeys.dim(1)
            let backfill = broadcast(
                MLXArray(Int32(previous) ..< Int32(offset))[.newAxis, .newAxis, 0...],
                to: [3, newKeys.dim(0), seqLen])
            storedPositionIds = reservePositions(storedPositionIds, used: previous, for: backfill)
            storedPositionIds![0..., 0..., previous ..< offset] = backfill
        }

        return keys![0..., ..<offset, 0...]
    }

    /// The pooled keys `[B, offset / ratio, D]` of every complete block.
    func pooledBlocks(ratio: Int, pool: (MLXArray, Int, MLXArray?) -> MLXArray) -> MLXArray {
        if ratio != pooledRatio {
            pooledRatio = ratio
            pooledCount = 0
        }
        let blockCount = offset / ratio
        if blockCount > pooledCount, let keys {
            let first = pooledCount
            let blockPosIds: MLXArray? = storedPositionIds.map { pos in
                let starts = MLXArray(
                    stride(from: first * ratio, to: blockCount * ratio, by: ratio).map(Int32.init))
                return take(pos[0..., 0..., ..<offset], starts, axis: 2)
            }
            let new = pool(
                keys[0..., (first * ratio) ..< (blockCount * ratio), 0...], first, blockPosIds)
            pooled = reserve(pooled, used: first, for: new)
            pooled![0..., first ..< blockCount, 0...] = new
            pooledCount = blockCount
        }
        guard let pooled else {
            preconditionFailure("Qwen4MoEIndexerKeyCache has no complete block")
        }
        return pooled[0..., ..<blockCount, 0...]
    }

    override func innerState() -> [MLXArray] {
        [keys, pooled, storedPositionIds].compactMap { $0 }
    }

    override var state: [MLXArray] {
        get {
            guard let keys else { return [] }
            let trimmedKeys = offset == keys.dim(1) ? keys : keys[0..., ..<offset, 0...]
            guard let storedPositionIds else { return [trimmedKeys] }
            let trimmedPos =
                offset == storedPositionIds.dim(2)
                ? storedPositionIds : storedPositionIds[0..., 0..., ..<offset]
            return [trimmedKeys, trimmedPos]
        }
        set {
            precondition(
                newValue.count <= 2, "Qwen4MoEIndexerKeyCache state holds at most two arrays")
            keys = newValue.first
            storedPositionIds = newValue.count > 1 ? newValue[1] : nil
            offset = keys?.dim(1) ?? 0
            pooled = nil
            pooledCount = 0
        }
    }

    override var isTrimmable: Bool { true }

    @discardableResult
    override func trim(_ n: Int) -> Int {
        let trimmed = Swift.min(Swift.max(n, 0), offset)
        offset -= trimmed
        pooledCount = Swift.min(pooledCount, offset / pooledRatio)
        return trimmed
    }

    override func copy() -> any KVCache {
        let new = Qwen4MoEIndexerKeyCache()
        let s = state
        if !s.isEmpty {
            new.state = s.map { $0[.ellipsis] }
        }
        if let pooled, pooledCount > 0 {
            new.pooled = pooled[0..., ..<pooledCount, 0...]
            new.pooledCount = pooledCount
            new.pooledRatio = pooledRatio
        }
        return new
    }

    override func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        preconditionFailure("Qwen4MoEIndexerKeyCache stores indexer keys; use append(_:)")
    }
}

/// Select, per query, a budget of compressed key blocks.
private final class Qwen4MoEQSAIndexer: Module {
    let heads: Int
    let headDim: Int
    let tokenBudget: Int
    let compressRatio: Int
    let blockTopK: Int

    @ModuleInfo(key: "index_qk_proj") var indexQKProj: Linear
    @ModuleInfo(key: "q_layernorm") var qLayerNorm: Qwen4MoERMSNorm
    @ModuleInfo(key: "k_layernorm") var kLayerNorm: Qwen4MoERMSNorm
    let rope: RoPE
    let blockRope: RoPE
    let mrope: Qwen4MoERotaryEmbedding

    init(_ args: Qwen4MoETextConfiguration) {
        heads = args.indexerHeads
        headDim = args.indexerHeadDim
        tokenBudget = args.indexerBudget
        compressRatio = args.indexerCompressRatio
        blockTopK = tokenBudget / compressRatio
        _indexQKProj.wrappedValue = Linear(
            args.hiddenSize, (heads + args.indexerKVHeads) * headDim, bias: false)
        _qLayerNorm.wrappedValue = Qwen4MoERMSNorm(dimensions: headDim, eps: args.rmsNormEps)
        _kLayerNorm.wrappedValue = Qwen4MoERMSNorm(dimensions: headDim, eps: args.rmsNormEps)
        let rotaryDim = Int(Float(args.headDim) * args.partialRotaryFactor)
        rope = RoPE(dimensions: rotaryDim, base: args.ropeTheta)
        blockRope = RoPE(dimensions: rotaryDim, base: args.ropeTheta, scale: Float(compressRatio))
        mrope = Qwen4MoERotaryEmbedding(
            rotaryDim: rotaryDim, base: args.ropeTheta, mropeSection: args.mropeSection)
        super.init()
    }

    private func pool(
        _ keys: MLXArray, first: Int, blockPositionIds: MLXArray?
    ) -> MLXArray {
        let blocks = keys.reshaped(keys.dim(0), -1, compressRatio, headDim)
        let pooled = blocks.asType(.float32).mean(axis: 2).asType(keys.dtype)
        let normed = kLayerNorm(pooled)
        if let blockPositionIds {
            return mrope.apply(to: normed, positionIds: blockPositionIds)
        }
        return blockRope(normed, offset: first)
    }

    func callAsFunction(
        _ x: MLXArray, cache: Qwen4MoEIndexerKeyCache?, positionIds: MLXArray? = nil
    ) -> MLXArray? {
        let B = x.dim(0)
        let S = x.dim(1)
        let r = compressRatio
        let qk = indexQKProj(x)
        let split = heads * headDim
        let q = qk[.ellipsis, ..<split].reshaped(B, S, heads, headDim)
        var rawK = qk[.ellipsis, split...].reshaped(B, S, headDim)

        let offset = cache?.offset ?? 0
        if let cache {
            rawK = cache.append(rawK, positionIds: positionIds)
        }
        let kvLength = rawK.dim(1)

        if kvLength <= tokenBudget {
            return nil
        }

        let blockCount = kvLength / r
        let pooled: MLXArray
        if let cache {
            pooled = cache.pooledBlocks(ratio: r, pool: pool)
        } else {
            let blockPosIds: MLXArray? = positionIds.map { pos in
                let starts = MLXArray(stride(from: 0, to: blockCount * r, by: r).map(Int32.init))
                return take(pos, starts, axis: 2)
            }
            pooled = pool(
                rawK[0..., ..<(blockCount * r), 0...], first: 0, blockPositionIds: blockPosIds)
        }

        let normedQ = qLayerNorm(q).transposed(0, 2, 1, 3)
        let queries =
            positionIds.map { mrope.apply(to: normedQ, positionIds: $0) }
            ?? rope(normedQ, offset: offset)

        var scores = einsum(
            "bhsd,bnd->bsnh", queries.asType(.float32), pooled.asType(.float32))
        scores = maximum(scores, 0).sum(axis: -1) / Float(headDim).squareRoot()

        let queryPositions = MLXArray(Int32(offset)) + MLXArray(Int32(0) ..< Int32(S))
        let completeBlocks = floorDivide(maximum(queryPositions + 1, 0), r)
        let visible = broadcast(
            MLXArray(Int32(0) ..< Int32(blockCount)) .< completeBlocks[0..., .newAxis],
            to: [B, S, blockCount])
        scores = MLX.where(visible, scores, MLXArray(-Float.infinity))

        let k = Swift.min(blockTopK, blockCount)
        let top = stopGradient(argPartition(-scores, kth: k - 1, axis: -1)[.ellipsis, ..<k])
        let picked = takeAlong(visible, top, axis: -1)

        var tokens =
            top[.ellipsis, .newAxis].asType(.int32) * Int32(r) + MLXArray(Int32(0) ..< Int32(r))
        tokens = MLX.where(picked[.ellipsis, .newAxis], tokens, MLXArray(Int32(kvLength)))
        tokens = tokens.reshaped(B, S, -1)
        var keep = MLXArray.zeros([B, S, kvLength + 1], dtype: .bool)
        keep = putAlong(
            keep, tokens, values: broadcast(MLXArray(true), to: tokens.shape), axis: -1)
        keep = keep[.ellipsis, ..<kvLength]

        let ownStart = completeBlocks * Int32(r)
        let columns = MLXArray(Int32(0) ..< Int32(kvLength))
        let queryColumns = MLXArray(Int32(kvLength - S) ..< Int32(kvLength))[0..., .newAxis]
        let own = (columns .>= ownStart[0..., .newAxis]) .&& (columns .<= queryColumns)
        return expandedDimensions(keep .|| own, axis: 1)
    }
}

private final class Qwen4MoEAttention: Module {
    let heads: Int
    let kvHeads: Int
    let headDim: Int
    let scale: Float

    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear
    @ModuleInfo(key: "q_norm") var qNorm: Qwen4MoERMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: Qwen4MoERMSNorm
    @ModuleInfo(key: "indexer") var indexer: Qwen4MoEQSAIndexer
    let rope: RoPE
    let mrope: Qwen4MoERotaryEmbedding

    init(_ args: Qwen4MoETextConfiguration) {
        heads = args.attentionHeads
        kvHeads = args.kvHeads
        headDim = args.headDim
        scale = pow(Float(headDim), -0.5)
        let d = args.hiddenSize
        _qProj.wrappedValue = Linear(d, heads * headDim * 2, bias: false)
        _kProj.wrappedValue = Linear(d, kvHeads * headDim, bias: false)
        _vProj.wrappedValue = Linear(d, kvHeads * headDim, bias: false)
        _oProj.wrappedValue = Linear(heads * headDim, d, bias: false)
        _qNorm.wrappedValue = Qwen4MoERMSNorm(dimensions: headDim, eps: args.rmsNormEps)
        _kNorm.wrappedValue = Qwen4MoERMSNorm(dimensions: headDim, eps: args.rmsNormEps)
        _indexer.wrappedValue = Qwen4MoEQSAIndexer(args)
        let rotaryDim = Int(Float(args.headDim) * args.partialRotaryFactor)
        rope = RoPE(dimensions: rotaryDim, base: args.ropeTheta)
        mrope = Qwen4MoERotaryEmbedding(
            rotaryDim: rotaryDim, base: args.ropeTheta, mropeSection: args.mropeSection)
        super.init()
    }

    func callAsFunction(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: CacheList?,
        positionIds: MLXArray? = nil
    ) -> MLXArray {
        let B = x.dim(0)
        let S = x.dim(1)
        let kvCache = cache?[0]
        let indexerCache = cache.map { list -> Qwen4MoEIndexerKeyCache in
            guard let keys = list[1] as? Qwen4MoEIndexerKeyCache else {
                preconditionFailure(
                    "qwen4_moe attention cache must come from newCache(parameters:)")
            }
            return keys
        }

        let qSplit = qProj(x).reshaped(B, S, heads, -1).split(parts: 2, axis: -1)
        let gate = qSplit[1].reshaped(B, S, -1)
        var queries = qNorm(qSplit[0]).transposed(0, 2, 1, 3)
        var keys = kNorm(kProj(x).reshaped(B, S, kvHeads, -1)).transposed(0, 2, 1, 3)
        let values = vProj(x).reshaped(B, S, kvHeads, -1).transposed(0, 2, 1, 3)

        if let positionIds {
            let (cosVals, sinVals) = mrope.frequencies(
                positionIds: positionIds, dtype: queries.dtype)
            queries = mrope.apply(to: queries, cos: cosVals, sin: sinVals)
            keys = mrope.apply(to: keys, cos: cosVals, sin: sinVals)
        } else {
            let offset = kvCache?.ropeOffset
            queries = applyRotaryPosition(rope, to: queries, offset: offset)
            keys = applyRotaryPosition(rope, to: keys, offset: offset)
        }

        let sparse = indexer(x, cache: indexerCache, positionIds: positionIds)

        let output = attentionWithCacheUpdate(
            queries: queries, keys: keys, values: values, cache: kvCache, scale: scale,
            mask: sparse.map { .array($0) } ?? mask)
        return oProj(output.transposed(0, 2, 1, 3).reshaped(B, S, -1) * sigmoid(gate))
    }
}

// MARK: - Gated DeltaNet

private func keepLast(_ x: MLXArray, n: Int, lengths: MLXArray?) -> MLXArray {
    guard let lengths else {
        return contiguous(x[0..., (x.dim(1) - n)...])
    }
    var positions =
        clip(lengths, min: 0, max: x.dim(1) - n)[0..., .newAxis] + MLXArray(Int32(0) ..< Int32(n))
    if x.ndim == 3 {
        positions = positions[.ellipsis, .newAxis]
    }
    return takeAlong(x, positions, axis: 1)
}

private final class Qwen4MoEGatedDeltaNet: Module {
    let numValueHeads: Int
    let numKeyHeads: Int
    let keyHeadDim: Int
    let valueHeadDim: Int
    let keyDim: Int
    let valueDim: Int
    let convKernelSize: Int
    let convDim: Int

    @ModuleInfo(key: "conv1d") var conv1d: Conv1d
    @ModuleInfo(key: "in_proj_qkv") var inProjQKV: Linear
    @ModuleInfo(key: "in_proj_z") var inProjZ: Linear
    @ModuleInfo(key: "in_proj_b") var inProjB: Linear
    @ModuleInfo(key: "in_proj_a") var inProjA: Linear
    @ParameterInfo(key: "dt_bias") var dtBias: MLXArray
    @ParameterInfo(key: "A_log") var aLog: MLXArray
    @ModuleInfo(key: "norm") var norm: Qwen4MoERMSNormGated
    @ModuleInfo(key: "out_proj") var outProj: Linear

    init(_ args: Qwen4MoETextConfiguration) {
        numValueHeads = args.linearNumValueHeads
        numKeyHeads = args.linearNumKeyHeads
        keyHeadDim = args.linearKeyHeadDim
        valueHeadDim = args.linearValueHeadDim
        keyDim = keyHeadDim * numKeyHeads
        valueDim = valueHeadDim * numValueHeads
        convKernelSize = args.linearConvKernelDim
        convDim = keyDim * 2 + valueDim
        let d = args.hiddenSize

        _conv1d.wrappedValue = Conv1d(
            inputChannels: convDim, outputChannels: convDim, kernelSize: convKernelSize,
            padding: 0, groups: convDim, bias: false)
        _inProjQKV.wrappedValue = Linear(d, convDim, bias: false)
        _inProjZ.wrappedValue = Linear(d, valueDim, bias: false)
        _inProjB.wrappedValue = Linear(d, numValueHeads, bias: false)
        _inProjA.wrappedValue = Linear(d, numValueHeads, bias: false)
        _dtBias.wrappedValue = MLXArray.ones([numValueHeads])
        _aLog.wrappedValue = MLXArray.zeros([numValueHeads])
        _norm.wrappedValue = Qwen4MoERMSNormGated(
            dimensions: valueHeadDim, activation: args.outputGateType, eps: args.rmsNormEps)
        _outProj.wrappedValue = Linear(valueDim, d, bias: false)
        super.init()
    }

    func callAsFunction(_ x: MLXArray, mask: MLXArray?, cache: ArraysCache?) -> MLXArray {
        let B = x.dim(0)
        let S = x.dim(1)
        var mixedQKV = inProjQKV(x)
        let z = inProjZ(x).reshaped(B, S, numValueHeads, valueHeadDim)
        let b = inProjB(x)
        let a = inProjA(x)

        let convState =
            cache?[0] ?? MLXArray.zeros([B, convKernelSize - 1, convDim], dtype: x.dtype)
        if let mask {
            mixedQKV = MLX.where(
                mask[.ellipsis, .newAxis], mixedQKV, MLXArray(0, dtype: mixedQKV.dtype))
        }
        let convInput = concatenated([convState, mixedQKV], axis: 1)
        if let cache {
            cache[0] = keepLast(convInput, n: convKernelSize - 1, lengths: cache.currentLengths)
        }
        let convOut = silu(conv1d(convInput))

        let qkv = MLX.split(convOut, indices: [keyDim, 2 * keyDim], axis: -1)
        var q = qkv[0].reshaped(B, S, numKeyHeads, keyHeadDim)
        var k = qkv[1].reshaped(B, S, numKeyHeads, keyHeadDim)
        let v = qkv[2].reshaped(B, S, numValueHeads, valueHeadDim)

        let invScale = pow(Float(keyHeadDim), -0.5)
        let qkEps = 1e-6 * invScale * invScale
        q =
            MLXArray(invScale * invScale).asType(q.dtype)
            * MLXFast.rmsNorm(q, weight: .mlxNone, eps: qkEps)
        k = MLXArray(invScale).asType(k.dtype) * MLXFast.rmsNorm(k, weight: .mlxNone, eps: qkEps)

        let (out, state) = gatedDeltaUpdate(
            q: q, k: k, v: v, a: a, b: b, aLog: aLog, dtBias: dtBias,
            state: cache?[1], mask: mask, useKernel: !training)
        if let cache {
            cache[1] = state
            cache.advance(S)
        }

        return outProj(norm(out, gate: z).reshaped(B, S, -1))
    }
}

// MARK: - MoE

private final class Qwen4MoEMLP: Module, UnaryLayer {
    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "up_proj") var upProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear

    init(dimensions: Int, hiddenDimensions: Int) {
        _gateProj.wrappedValue = Linear(dimensions, hiddenDimensions, bias: false)
        _upProj.wrappedValue = Linear(dimensions, hiddenDimensions, bias: false)
        _downProj.wrappedValue = Linear(hiddenDimensions, dimensions, bias: false)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        downProj(qwen4SwiGLU(gateProj(x), upProj(x)))
    }
}

private final class Qwen4MoESparseMoeBlock: Module, UnaryLayer {
    let layerIndex: Int
    let topK: Int
    private let streamer: Qwen4MoEStreamer?

    @ModuleInfo(key: "gate") var gate: Linear
    @ModuleInfo(key: "switch_mlp") var switchMLP: SwitchGLU?
    @ModuleInfo(key: "shared_expert") var sharedExpert: Qwen4MoEMLP
    @ModuleInfo(key: "shared_expert_gate") var sharedExpertGate: Linear

    init(_ args: Qwen4MoETextConfiguration, layerIndex: Int, streamer: Qwen4MoEStreamer?) {
        self.layerIndex = layerIndex
        self.topK = args.numExpertsPerTok
        self.streamer = streamer
        _gate.wrappedValue = Linear(args.hiddenSize, args.numExperts, bias: false)
        if streamer == nil {
            _switchMLP.wrappedValue = SwitchGLU(
                inputDims: args.hiddenSize, hiddenDims: args.moeIntermediateSize,
                numExperts: args.numExperts)
        }
        _sharedExpert.wrappedValue = Qwen4MoEMLP(
            dimensions: args.hiddenSize, hiddenDimensions: args.sharedExpertIntermediateSize)
        _sharedExpertGate.wrappedValue = Linear(args.hiddenSize, 1, bias: false)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let logits = gate(x.asType(.float32))
        let indices = stopGradient(
            argPartition(-logits, kth: topK - 1, axis: -1)[.ellipsis, ..<topK])
        let weights = softmax(takeAlong(logits, indices, axis: -1), axis: -1)
        if let streamer {
            if streamer.isIdentityFullCache {
                let routed = streamer.forwardExperts(
                    layer: layerIndex, x: x, indices: indices, weights: weights)
                return routed + sigmoid(sharedExpertGate(x)) * sharedExpert(x)
            }
            let shared = sigmoid(sharedExpertGate(x)) * sharedExpert(x)
            let routed = streamer.forwardExperts(
                layer: layerIndex,
                x: x,
                indices: indices,
                weights: weights,
                onBeforeIO: {
                    asyncEval(weights, shared)
                })
            return routed + shared
        }
        let routed = (switchMLP!(x, indices) * weights[.ellipsis, .newAxis]).sum(axis: -2)
            .asType(x.dtype)
        return routed + sigmoid(sharedExpertGate(x)) * sharedExpert(x)
    }
}

// MARK: - Hyper-connections

private final class Qwen4MoEGatedResidual: Module {
    let hc: Int
    let d: Int
    let lowrank: Int
    let useCombine: Bool
    private let invHC: Float

    @ModuleInfo(key: "hc_norm") var hcNorm: Qwen4MoERMSNorm
    @ModuleInfo(key: "input_mix_weight_down") var inputMixWeightDown: Linear
    @ModuleInfo(key: "input_mix_weight_up") var inputMixWeightUp: Linear

    init(_ args: Qwen4MoETextConfiguration, useCombine: Bool = true) {
        hc = args.hcCount
        d = args.hiddenSize
        lowrank = args.hcLowrank
        self.useCombine = useCombine
        self.invHC = Float(1) / Float(args.hcCount)
        let hcDim = hc * d
        _hcNorm.wrappedValue = Qwen4MoERMSNorm(
            dimensions: hcDim, groupSize: d, eps: args.rmsNormEps)
        _inputMixWeightDown.wrappedValue = Linear(
            hcDim, lowrank + (useCombine ? hc : 0), bias: false)
        _inputMixWeightUp.wrappedValue = Linear(lowrank, hcDim, bias: false)
        super.init()
    }

    func callAsFunction(_ hyper: MLXArray) -> (mixed: MLXArray, inject: MLXArray?) {
        let normed = hcNorm(hyper)
        let down = inputMixWeightDown(normed)
        let wDown = silu(down[.ellipsis, ..<lowrank] * invHC)
        let up = inputMixWeightUp(wDown)
        let prefix = Array(up.shape.dropLast())
        let mixed = qwen4MixWeightedMeanCompiled(
            up.reshaped(prefix + [hc, d]),
            normed.reshaped(prefix + [hc, d]))
        guard useCombine else { return (mixed, nil) }
        return (mixed, qwen4DoubleSigmoidCompiled(down[.ellipsis, lowrank...] * invHC))
    }
}

private func injectResidual(_ hyper: MLXArray, _ x: MLXArray, _ inject: MLXArray) -> MLXArray {
    let hc = inject.dim(-1)
    let d = x.dim(-1)
    let prefix = Array(x.shape.dropLast())
    return qwen4InjectResidualCompiled(
        hyper.reshaped(prefix + [hc, d]),
        expandedDimensions(x, axis: -2),
        expandedDimensions(inject, axis: -1)
    ).reshaped(hyper.shape)
}

// MARK: - N-gram embedding (PLE)

enum Qwen4MoENGramHash {
    static let gamma: UInt64 = 0x9E37_79B9_7F4A_7C15
    static let m1: UInt64 = 0xBF58_476D_1CE4_E5B9
    static let m2: UInt64 = 0x94D0_49BB_1331_11EB
    static let layerSeedPrime = 10007

    static func splitmix64(_ value: UInt64) -> UInt64 {
        var v = value &+ gamma
        v = (v ^ (v >> 30)) &* m1
        v = (v ^ (v >> 27)) &* m2
        return v ^ (v >> 31)
    }

    static func multipliers(vocabularySize: Int, ngramSize: Int, seed: Int) -> [Int64] {
        let half = UInt64(Swift.max(1, Int.max / Swift.max(vocabularySize, 1) / 2))
        let seed = UInt64(bitPattern: Int64(seed))
        return (0 ..< ngramSize).map { i in
            Int64(2 * (splitmix64(seed &+ gamma &* UInt64(i + 1)) % half) + 1)
        }
    }

    static func isPrime(_ v: Int) -> Bool {
        if v < 2 { return false }
        if v % 2 == 0 { return v == 2 }
        var d = 3
        while d * d <= v {
            if v % d == 0 { return false }
            d += 2
        }
        return true
    }

    static func primes(from start: Int, skipping skip: Int, count: Int) -> [Int] {
        var result: [Int] = []
        var seen = 0
        var candidate = start
        while result.count < count {
            if isPrime(candidate) {
                if seen >= skip { result.append(candidate) }
                seen += 1
            }
            candidate += 1
        }
        return result
    }
}

/// N-gram hash tables, one per head (resident `[Embedding]` or SSD-streamed via `Qwen4MoEStreamer`).
private final class Qwen4MoENGramEmbedding: Module {
    let layerIndex: Int
    let ngramSize: Int
    let headsPerNgram: Int
    let ngramHeads: Int
    let eosTokenId: Int
    let headVocabSizes: [Int]
    let mults: [Int64]
    let sizes: [Int64]
    private let streamer: Qwen4MoEStreamer?

    @ModuleInfo(key: "ngram_embedding") var ngramEmbedding: [Embedding]

    let _mults: MLXArray
    let _sizes: MLXArray
    let _offsets: MLXArray

    init(
        _ args: Qwen4MoETextConfiguration,
        layerIndex: Int,
        pleLayerIndex: Int,
        streamer: Qwen4MoEStreamer?
    ) {
        self.layerIndex = layerIndex
        self.streamer = streamer
        ngramSize = args.ngramSize
        headsPerNgram = args.headsPerNgram
        ngramHeads = (ngramSize - 1) * headsPerNgram
        eosTokenId = args.eosTokenId
        let headDim = args.pleEmbedDim / ngramHeads

        let vocabPrimes = Qwen4MoENGramHash.primes(
            from: args.ngramVocabSizeBase, skipping: pleLayerIndex * ngramHeads,
            count: ngramHeads)
        headVocabSizes = vocabPrimes
        if streamer == nil {
            _ngramEmbedding.wrappedValue = vocabPrimes.map {
                Embedding(embeddingCount: $0, dimensions: headDim)
            }
        } else {
            _ngramEmbedding.wrappedValue = []
        }

        let multipliers = Qwen4MoENGramHash.multipliers(
            vocabularySize: args.vocabularySize, ngramSize: ngramSize,
            seed: args.seed + Qwen4MoENGramHash.layerSeedPrime * pleLayerIndex)
        let sizesInt64 = vocabPrimes.map(Int64.init)
        self.mults = multipliers
        self.sizes = sizesInt64
        _mults = MLXArray(multipliers)
        _sizes = MLXArray(sizesInt64)
        _offsets = MLXArray(vocabPrimes.indices.map { Int64(vocabPrimes[..<$0].reduce(0, +)) })
        super.init()
    }

    static func readFlatInt64(_ array: MLXArray) -> [Int64] {
        let count = array.size
        guard count > 0 else { return [] }
        switch array.dtype {
        case .int32:
            let raw = array.asData(access: .noCopyIfContiguous)
            if raw.data.count >= count * MemoryLayout<Int32>.stride {
                return raw.data.withUnsafeBytes { buf in
                    let typed = buf.bindMemory(to: Int32.self)
                    var out = [Int64](repeating: 0, count: count)
                    for i in 0 ..< count {
                        out[i] = Int64(typed[i])
                    }
                    return out
                }
            }
            return array.asArray(Int32.self).map(Int64.init)
        case .int64:
            let raw = array.asData(access: .noCopyIfContiguous)
            if raw.data.count >= count * MemoryLayout<Int64>.stride {
                return raw.data.withUnsafeBytes { buf in
                    Array(buf.bindMemory(to: Int64.self).prefix(count))
                }
            }
            return array.asArray(Int64.self)
        default:
            return array.asType(.int64).asArray(Int64.self)
        }
    }

    /// Pure-CPU n-gram hashing matching `ngramTokens` + splitmix64 XOR mixing + modulo exactly,
    /// with zero GPU barriers.
    func computeHashedCPU(
        idsFlat: [Int64],
        previousFlat: [Int64],
        batch: Int,
        seqLen: Int
    ) -> [Int64] {
        guard batch > 0, seqLen > 0 else { return [] }
        let n = ngramSize
        let prevLen = n - 1
        let eos = Int64(eosTokenId)
        var out = [Int64](repeating: 0, count: batch * seqLen * ngramHeads)

        for b in 0 ..< batch {
            let prevBase = b * prevLen
            let idBase = b * seqLen
            for t in 0 ..< seqLen {
                @inline(__always)
                func hist(_ pos: Int) -> Int64 {
                    pos < prevLen ? previousFlat[prevBase + pos] : idsFlat[idBase + (pos - prevLen)]
                }

                let tok0 = hist(n - 1 + t)
                var prevTok = hist(n - 2 + t)
                var mixed = tok0 &* mults[0]
                let outBase = (idBase + t) * ngramHeads

                for s in 1 ..< n {
                    let tokS: Int64
                    if s == 1 {
                        tokS = prevTok
                    } else {
                        let older = hist(n - 1 - s + t)
                        tokS = (prevTok == eos) ? eos : older
                        prevTok = tokS
                    }
                    mixed = mixed ^ (tokS &* mults[s])
                    let lo = (s - 1) * headsPerNgram
                    for hOff in 0 ..< headsPerNgram {
                        let h = lo + hOff
                        let size = sizes[h]
                        let r = mixed % size
                        out[outBase + h] = r >= 0 ? r : r + size
                    }
                }
            }
        }
        return out
    }

    /// Computes the trailing `ngramSize - 1` history tokens XORed with `eosTokenId` on CPU
    /// so `cache[3]` stays evaluated without scheduling GPU ops.
    func makeNextPreviousXOR(
        idsFlat: [Int64],
        previousFlat: [Int64],
        batch: Int,
        seqLen: Int,
        dtype: DType
    ) -> MLXArray {
        let prevLen = ngramSize - 1
        let eos = Int64(eosTokenId)
        let total = batch * prevLen
        if dtype == .int32 {
            var next = [Int32](repeating: 0, count: total)
            for b in 0 ..< batch {
                let prevBase = b * prevLen
                let idBase = b * seqLen
                for p in 0 ..< prevLen {
                    let histPos = seqLen + p
                    let rawTok = histPos < prevLen
                        ? previousFlat[prevBase + histPos]
                        : idsFlat[idBase + (histPos - prevLen)]
                    next[prevBase + p] = Int32(truncatingIfNeeded: rawTok ^ eos)
                }
            }
            return next.withUnsafeBufferPointer { MLXArray($0, [batch, prevLen]) }
        } else {
            var next = [Int64](repeating: 0, count: total)
            for b in 0 ..< batch {
                let prevBase = b * prevLen
                let idBase = b * seqLen
                for p in 0 ..< prevLen {
                    let histPos = seqLen + p
                    let rawTok = histPos < prevLen
                        ? previousFlat[prevBase + histPos]
                        : idsFlat[idBase + (histPos - prevLen)]
                    next[prevBase + p] = rawTok ^ eos
                }
            }
            let arr = next.withUnsafeBufferPointer { MLXArray($0, [batch, prevLen]) }
            return dtype == .int64 ? arr : arr.asType(dtype)
        }
    }

    private func ngramTokens(_ history: MLXArray) -> [MLXArray] {
        let n = ngramSize
        let new = history.dim(1) - (n - 1)
        var tokens = [history[0..., (n - 1)...], history[0..., (n - 2) ..< (n - 2 + new)]]
        for s in 2 ..< n {
            let older = history[0..., (n - 1 - s) ..< (n - 1 - s + new)]
            tokens.append(
                MLX.where(tokens.last! .== eosTokenId, MLXArray(Int64(eosTokenId)), older))
        }
        return tokens
    }

    func callAsFunction(_ ids: MLXArray, cache: ArraysCache?, targetDType: DType) -> MLXArray {
        let n = ngramSize
        let previous =
            cache?[3].map { $0 ^ eosTokenId }
            ?? MLXArray.full(
                [ids.dim(0), n - 1], values: MLXArray(eosTokenId), dtype: ids.dtype)
        let history = concatenated([previous, ids], axis: 1)
        if let cache {
            cache[3] = keepLast(history, n: n - 1, lengths: cache.currentLengths) ^ eosTokenId
        }

        let tokens = ngramTokens(history.asType(.int64))

        var mixed = tokens[0] * _mults[0]
        var rows: [MLXArray] = []
        for s in 1 ..< n {
            mixed = mixed ^ (tokens[s] * _mults[s])
            let lo = (s - 1) * headsPerNgram
            rows.append(mixed[.ellipsis, .newAxis] % _sizes[lo ..< (lo + headsPerNgram)])
        }
        let hashed = concatenated(rows, axis: -1)

        if let streamer {
            return streamer.lookupNGram(layer: layerIndex, hashed: hashed, targetDType: targetDType)
        }

        return concatenated(
            ngramEmbedding.enumerated().map { h, table in table(hashed[.ellipsis, h]) },
            axis: -1)
    }

    func rebuiltConstant(_ name: String) -> MLXArray? {
        switch name {
        case "layer_multipliers": _mults
        case "ngram_heads_vocab_sizes": _sizes
        case "ngram_heads_offsets": _offsets
        default: nil
        }
    }
}

private final class Qwen4MoEPLELayer: Module {
    let d: Int
    let hc: Int
    let shortConvStateLength: Int

    @ModuleInfo(key: "ple_embedding") var pleEmbedding: Qwen4MoENGramEmbedding
    @ModuleInfo(key: "key_proj") var keyProj: Linear
    @ModuleInfo(key: "value_proj") var valueProj: Linear
    @ModuleInfo(key: "norm_key") var normKey: Qwen4MoERMSNorm
    @ModuleInfo(key: "norm_query") var normQuery: Qwen4MoERMSNorm
    @ModuleInfo(key: "norm_conv") var normConv: Qwen4MoERMSNorm
    @ModuleInfo(key: "conv1d") var conv1d: Conv1d

    init(
        _ args: Qwen4MoETextConfiguration,
        layerIndex: Int,
        pleLayerIndex: Int,
        streamer: Qwen4MoEStreamer?
    ) {
        d = args.hiddenSize
        hc = args.hcCount
        let hcDim = d * hc
        let k = args.pleConvKernelSize
        let dilation = args.ngramSize
        shortConvStateLength = (k - 1) * dilation
        _pleEmbedding.wrappedValue = Qwen4MoENGramEmbedding(
            args, layerIndex: layerIndex, pleLayerIndex: pleLayerIndex, streamer: streamer)
        _keyProj.wrappedValue = Linear(args.pleEmbedDim, hcDim, bias: false)
        _valueProj.wrappedValue = Linear(args.pleEmbedDim, d, bias: false)
        _normKey.wrappedValue = Qwen4MoERMSNorm(
            dimensions: hcDim, groupSize: d, eps: args.rmsNormEps)
        _normQuery.wrappedValue = Qwen4MoERMSNorm(
            dimensions: hcDim, groupSize: d, eps: args.rmsNormEps)
        _normConv.wrappedValue = Qwen4MoERMSNorm(
            dimensions: hcDim, groupSize: d, eps: args.rmsNormEps)
        _conv1d.wrappedValue = Conv1d(
            inputChannels: hcDim, outputChannels: hcDim, kernelSize: k, dilation: dilation,
            groups: hcDim, bias: false)
        super.init()
    }

    private func shortConv(_ x: MLXArray, cache: ArraysCache?) -> MLXArray {
        let n = shortConvStateLength
        let state = cache?[2] ?? MLXArray.zeros([x.dim(0), n, x.dim(-1)], dtype: x.dtype)
        let full = concatenated([state, x], axis: 1)
        if let cache {
            cache[2] = keepLast(full, n: n, lengths: cache.currentLengths)
        }
        return silu(conv1d(full))
    }

    func callAsFunction(
        _ hidden: MLXArray,
        ids: MLXArray,
        cache: ArraysCache?,
        mask: MLXArray?,
        prefetchedEmbedding: Qwen4PLEPrefetchHandle? = nil
    ) -> MLXArray {
        let embedding: MLXArray
        if let prefetchedEmbedding, mask == nil {
            let fetched = prefetchedEmbedding.wait()
            embedding = fetched.dtype == hidden.dtype ? fetched : fetched.asType(hidden.dtype)
        } else {
            var maskedIds = ids
            if let mask {
                maskedIds = MLX.where(
                    mask, maskedIds, MLXArray(pleEmbedding.eosTokenId, dtype: maskedIds.dtype))
            }
            embedding = pleEmbedding(maskedIds, cache: cache, targetDType: hidden.dtype)
        }

        let prefix = Array(hidden.shape.dropLast())
        let key = normKey(keyProj(embedding)).reshaped(prefix + [hc, d])
        let value = valueProj(embedding)
        let query = normQuery(hidden).reshaped(prefix + [hc, d])

        var gate = (key * query).sum(axis: -1, keepDims: true) / Float(d).squareRoot()
        gate = sqrt(maximum(abs(gate), Float(1e-6))) * sign(gate)
        var gated = (sigmoid(gate) * value[.ellipsis, .newAxis, 0...]).reshaped(prefix + [-1])
        if let mask {
            gated = MLX.where(mask[.ellipsis, .newAxis], gated, MLXArray(0, dtype: gated.dtype))
        }

        return gated + shortConv(normConv(gated), cache: cache)
    }
}

// MARK: - Model

private final class Qwen4MoEDecoderLayer: Module {
    let isLinear: Bool

    @ModuleInfo(key: "linear_attn") var linearAttn: Qwen4MoEGatedDeltaNet?
    @ModuleInfo(key: "self_attn") var selfAttn: Qwen4MoEAttention?
    @ModuleInfo(key: "mlp") var mlp: Qwen4MoESparseMoeBlock
    @ModuleInfo(key: "ple") var ple: Qwen4MoEPLELayer?
    @ModuleInfo(key: "attn_hyper_connection") var attnHyperConnection: Qwen4MoEGatedResidual
    @ModuleInfo(key: "mlp_hyper_connection") var mlpHyperConnection: Qwen4MoEGatedResidual

    init(_ args: Qwen4MoETextConfiguration, layerIndex: Int, streamer: Qwen4MoEStreamer?) {
        isLinear = args.layerTypes[layerIndex] == "linear_attention"
        if isLinear {
            _linearAttn.wrappedValue = Qwen4MoEGatedDeltaNet(args)
        } else {
            _selfAttn.wrappedValue = Qwen4MoEAttention(args)
        }
        _mlp.wrappedValue = Qwen4MoESparseMoeBlock(args, layerIndex: layerIndex, streamer: streamer)
        // `ple_layer_ids` counts layers from 1.
        if let pleIndex = args.pleLayerIds.firstIndex(of: layerIndex + 1) {
            _ple.wrappedValue = Qwen4MoEPLELayer(
                args, layerIndex: layerIndex, pleLayerIndex: pleIndex, streamer: streamer)
        }
        _attnHyperConnection.wrappedValue = Qwen4MoEGatedResidual(args)
        _mlpHyperConnection.wrappedValue = Qwen4MoEGatedResidual(args)
        super.init()
    }

    func callAsFunction(
        _ h: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        convMask: MLXArray?,
        cache: KVCache?,
        ids: MLXArray,
        positionIds: MLXArray? = nil,
        plePrefetch: Qwen4PLEPrefetchHandle? = nil
    ) -> MLXArray {
        var h = h
        if isLinear {
            let cache = cache.map { cache -> ArraysCache in
                guard let arrays = cache as? ArraysCache else {
                    preconditionFailure(
                        "qwen4_moe linear cache must come from newCache(parameters:)")
                }
                return arrays
            }
            if let ple {
                h = h + ple(
                    h, ids: ids, cache: cache, mask: convMask, prefetchedEmbedding: plePrefetch)
            }
            let (x, inject) = attnHyperConnection(h)
            h = injectResidual(h, linearAttn!(x, mask: convMask, cache: cache), inject!)
        } else {
            let cache = cache.map { cache -> CacheList in
                guard let list = cache as? CacheList else {
                    preconditionFailure(
                        "qwen4_moe attention cache must come from newCache(parameters:)")
                }
                return list
            }
            let (x, inject) = attnHyperConnection(h)
            h = injectResidual(
                h, selfAttn!(x, mask: mask, cache: cache, positionIds: positionIds), inject!)
        }

        let (x, inject) = mlpHyperConnection(h)
        return injectResidual(h, mlp(x), inject!)
    }
}

private final class Qwen4MoEModelInner: Module {
    let hc: Int
    let firstAttention: Int
    let firstLinear: Int
    private let streamer: Qwen4MoEStreamer?
    private let pleLayerIndices: [Int]

    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    let layers: [Qwen4MoEDecoderLayer]
    @ModuleInfo(key: "hyper_connection_mixer") var hyperConnectionMixer: Qwen4MoEGatedResidual

    init(_ args: Qwen4MoETextConfiguration, streamer: Qwen4MoEStreamer?) {
        hc = args.hcCount
        firstAttention = args.layerTypes.firstIndex(of: "full_attention")!
        firstLinear = args.layerTypes.firstIndex(of: "linear_attention")!
        self.streamer = streamer
        _embedTokens.wrappedValue = Embedding(
            embeddingCount: args.vocabularySize, dimensions: args.hiddenSize)
        let builtLayers = (0 ..< args.hiddenLayers).map {
            Qwen4MoEDecoderLayer(args, layerIndex: $0, streamer: streamer)
        }
        layers = builtLayers
        pleLayerIndices = builtLayers.enumerated().compactMap { $0.element.ple != nil ? $0.offset : nil }
        _hyperConnectionMixer.wrappedValue = Qwen4MoEGatedResidual(args, useCombine: false)
        super.init()
    }

    func callAsFunction(
        _ ids: MLXArray,
        inputEmbeddings: MLXArray? = nil,
        positionIds: MLXArray? = nil,
        cache: [KVCache]?
    ) -> MLXArray {
        var h = inputEmbeddings ?? embedTokens(ids)

        let attentionCache = (cache?[firstAttention] as? CacheList)?[0]
        let mask = createAttentionMask(h: h, cache: attentionCache)
        let convMask = (cache?[firstLinear] as? ArraysCache)?.makeMask(N: h.dim(1))

        // Zero-sync CPU PLE hashing + background SSD prefetch kicked off BEFORE Layer 0 runs on GPU.
        var plePrefetches: [Int: Qwen4PLEPrefetchHandle] = [:]
        if let streamer, convMask == nil, !pleLayerIndices.isEmpty {
            let batch = ids.dim(0)
            let seqLen = ids.dim(1)
            if batch > 0, seqLen > 0 {
                var cachedIdsFlat: [Int64]?
                for pleLayerIdx in pleLayerIndices {
                    guard let ple = layers[pleLayerIdx].ple else { continue }
                    let pleCache = cache?[pleLayerIdx] as? ArraysCache
                    guard pleCache?.currentLengths == nil else { continue }

                    let idsFlat: [Int64]
                    if let existing = cachedIdsFlat {
                        idsFlat = existing
                    } else {
                        idsFlat = Qwen4MoENGramEmbedding.readFlatInt64(ids)
                        cachedIdsFlat = idsFlat
                    }

                    let emb = ple.pleEmbedding
                    let prevLen = emb.ngramSize - 1
                    let eos = Int64(emb.eosTokenId)
                    let previousFlat: [Int64]
                    if let storedPrev = pleCache?[3] {
                        let rawPrev = Qwen4MoENGramEmbedding.readFlatInt64(storedPrev)
                        previousFlat = rawPrev.map { $0 ^ eos }
                    } else {
                        previousFlat = [Int64](repeating: eos, count: batch * prevLen)
                    }

                    let hashedFlat = emb.computeHashedCPU(
                        idsFlat: idsFlat,
                        previousFlat: previousFlat,
                        batch: batch,
                        seqLen: seqLen)
                    if let pleCache {
                        pleCache[3] = emb.makeNextPreviousXOR(
                            idsFlat: idsFlat,
                            previousFlat: previousFlat,
                            batch: batch,
                            seqLen: seqLen,
                            dtype: ids.dtype)
                    }
                    plePrefetches[pleLayerIdx] = streamer.startPLEPrefetch(
                        layer: pleLayerIdx,
                        hashedFlat: hashedFlat,
                        batch: batch,
                        seqLen: seqLen,
                        headsCount: emb.ngramHeads,
                        targetDType: h.dtype)
                }
            }
        }

        h = tiled(h, repetitions: [1, 1, hc])
        for (i, layer) in layers.enumerated() {
            h = layer(
                h, mask: mask, convMask: convMask, cache: cache?[i], ids: ids,
                positionIds: positionIds, plePrefetch: plePrefetches[i])
        }
        return hyperConnectionMixer(h).mixed
    }
}

public final class Qwen4MoEModel: Module, VLMModel, KVCacheDimensionProvider, MLXSSDStreamableModel {
    public let vocabularySize: Int
    public let kvHeads: [Int]

    let fullConfiguration: Qwen4MoEConfiguration
    let configuration: Qwen4MoETextConfiguration
    private let streamer: Qwen4MoEStreamer?
    private let _visionLock = NSLock()
    private var _lazyVisionTower: Qwen4MoEVisionModel?
    @ModuleInfo(key: "model") private var model: Qwen4MoEModelInner
    @ModuleInfo(key: "vision_tower") var visionTower: Qwen4MoEVisionModel?
    @ModuleInfo(key: "lm_head") private var lmHead: Linear?

    private init(_ args: Qwen4MoEConfiguration, streamer: Qwen4MoEStreamer?) {
        let text = args.text
        self.fullConfiguration = args
        self.configuration = text
        self.streamer = streamer
        self.vocabularySize = text.vocabularySize
        self.kvHeads = Array(repeating: text.kvHeads, count: text.hiddenLayers)
        _model.wrappedValue = Qwen4MoEModelInner(text, streamer: streamer)
        // In SSD-streamed mode, leave visionTower unloaded until an image/video is actually attached
        // so excludedCheckpointNamespaces skips the ~0.893 GB BF16 vision weights on text turns.
        if streamer == nil, let visionConfig = args.vision {
            _visionTower.wrappedValue = Qwen4MoEVisionModel(visionConfig)
        }
        if !text.tieWordEmbeddings {
            _lmHead.wrappedValue = Linear(text.hiddenSize, text.vocabularySize, bias: false)
        }
        Qwen4MoEIndexerKeyCache.register()
        super.init()
    }

    public convenience init(_ args: Qwen4MoEConfiguration) {
        self.init(args, streamer: nil)
    }

    public convenience init(
        _ args: Qwen4MoEConfiguration,
        streaming: Qwen4MoEStreamingConfig?
    ) throws {
        if let streaming {
            let streamer = try Qwen4MoEStreamer(
                textConfig: args.text,
                streamingConfig: streaming)
            self.init(args, streamer: streamer)
        } else {
            self.init(args, streamer: nil)
        }
    }

    // MARK: - MLXSSDStreamableModel & Diagnostics

    var isStreamingExpertsActive: Bool { streamer != nil }

    var streamingResidentSlotBytes: UInt64 { streamer?.residentSlotBytes ?? 0 }

    var isVisionTowerLoaded: Bool {
        if visionTower != nil { return true }
        return _visionLock.withLock { _lazyVisionTower != nil }
    }

    var streamingStats: Qwen4StreamingStats? {
        streamer?.statsSnapshot()
    }

    func resetStreamingStats() {
        streamer?.resetStats()
    }

    func releaseStreamingResources() {
        _visionLock.withLock {
            _lazyVisionTower = nil
        }
        streamer?.close()
    }

    func consumeStreamingError() -> Error? {
        streamer?.consumeError()
    }

    /// Loads `vision_tower` on demand from checkpoint shards in SSD-streamed mode.
    private func ensureVisionTowerLoaded() throws -> Qwen4MoEVisionModel {
        if let visionTower {
            return visionTower
        }
        return try _visionLock.withLock {
            if let existing = _lazyVisionTower {
                return existing
            }
            guard let visionConfig = fullConfiguration.vision, let streamer else {
                throw Qwen4MoEVisionError.missingVisionTower
            }
            let tower = Qwen4MoEVisionModel(visionConfig)
            let weights = try streamer.loadVisionWeights(inChannels: visionConfig.inChannels)
            try tower.update(parameters: ModuleParameters.unflattened(weights), verify: [.all])
            eval(tower)
            _lazyVisionTower = tower
            return tower
        }
    }

    /// Test helper: directly evaluates the PLE n-gram embedding for a layer (using resident tables
    /// when `streamer == nil`, or CPU hashing + CPU dequantization / async prefetch when streamed).
    func debugPLEEmbedding(
        layer: Int,
        ids: MLXArray,
        cache: ArraysCache?,
        targetDType: DType,
        usePrefetch: Bool = false
    ) -> MLXArray? {
        guard model.layers.indices.contains(layer), let ple = model.layers[layer].ple else {
            return nil
        }
        let emb = ple.pleEmbedding
        guard let streamer else {
            return emb(ids, cache: cache, targetDType: targetDType)
        }
        let batch = ids.dim(0)
        let seqLen = ids.dim(1)
        let idsFlat = Qwen4MoENGramEmbedding.readFlatInt64(ids)
        let prevLen = emb.ngramSize - 1
        let eos = Int64(emb.eosTokenId)
        let previousFlat: [Int64]
        if let storedPrev = cache?[3] {
            previousFlat = Qwen4MoENGramEmbedding.readFlatInt64(storedPrev).map { $0 ^ eos }
        } else {
            previousFlat = [Int64](repeating: eos, count: batch * prevLen)
        }
        let hashedFlat = emb.computeHashedCPU(
            idsFlat: idsFlat,
            previousFlat: previousFlat,
            batch: batch,
            seqLen: seqLen)
        if let cache {
            cache[3] = emb.makeNextPreviousXOR(
                idsFlat: idsFlat,
                previousFlat: previousFlat,
                batch: batch,
                seqLen: seqLen,
                dtype: ids.dtype)
        }
        if usePrefetch {
            return streamer.startPLEPrefetch(
                layer: layer,
                hashedFlat: hashedFlat,
                batch: batch,
                seqLen: seqLen,
                headsCount: emb.ngramHeads,
                targetDType: targetDType
            ).wait()
        }
        return streamer.lookupNGramCPU(
            layer: layer,
            hashedFlat: hashedFlat,
            batch: batch,
            seqLen: seqLen,
            headsCount: emb.ngramHeads,
            targetDType: targetDType)
    }

    // MARK: - Forward & Cache

    private func projectLogits(_ hidden: MLXArray) -> MLXArray {
        if let lmHead {
            return lmHead(hidden)
        }
        return model.embedTokens.asLinear(hidden)
    }

    private func attentionCacheOffset(in cache: [any KVCache]) -> Int {
        guard model.firstAttention < cache.count else { return cache.first?.offset ?? 0 }
        return (cache[model.firstAttention] as? CacheList)?[0].offset ?? cache.first?.offset ?? 0
    }

    private func makeOffsetPositionIds(
        batch: Int, seqLen: Int, cacheOffset: Int, ropeDelta: MLXArray
    ) -> MLXArray {
        var delta = MLXArray(Int32(cacheOffset)) + ropeDelta.asType(.int32)
        if delta.ndim == 0 {
            delta = delta.reshaped(1, 1)
        } else if delta.ndim == 1 {
            delta = delta[0..., .newAxis]
        }
        if delta.dim(0) == 1 && batch > 1 {
            delta = repeated(delta, count: batch, axis: 0)
        }
        let base =
            broadcast(MLXArray(Int32(0) ..< Int32(seqLen))[.newAxis, 0...], to: [batch, seqLen])
            + delta
        return broadcast(base[.newAxis, 0..., 0...], to: [3, batch, seqLen])
    }

    private func mergeVisualFeatures(
        _ features: MLXArray,
        into inputEmbeds: MLXArray,
        inputIds: MLXArray,
        tokenId: Int
    ) throws -> MLXArray {
        let maskValues = (inputIds .== MLXArray(Int32(tokenId))).asArray(Bool.self)
        var visualIndices: [Int32] = []
        visualIndices.reserveCapacity(maskValues.count)
        for (idx, isVisual) in maskValues.enumerated() where isVisual {
            visualIndices.append(Int32(idx))
        }

        let hiddenSize = inputEmbeds.dim(-1)
        guard visualIndices.count * hiddenSize == features.size else {
            throw Qwen4MoEVisionError.featureTokenMismatch(
                expected: visualIndices.count, actual: features.dim(0))
        }
        guard !visualIndices.isEmpty else { return inputEmbeds }

        let result = inputEmbeds.reshaped([-1, hiddenSize])
        result[MLXArray(visualIndices), 0...] = features.reshaped([
            visualIndices.count, hiddenSize,
        ])
        return result.reshaped(inputEmbeds.shape)
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        projectLogits(model(inputs, cache: cache))
    }

    public func callAsFunction(
        _ input: LMInput.Text, cache: [any KVCache]?, state: LMOutput.State?
    ) -> LMOutput {
        let tokens = input.tokens.ndim == 1 ? input.tokens[.newAxis, 0...] : input.tokens
        if let ropeDelta = state?[qwen4RopeDeltasKey] {
            let cacheOffset = cache.map { attentionCacheOffset(in: $0) } ?? 0
            let positionIds = makeOffsetPositionIds(
                batch: tokens.dim(0), seqLen: tokens.dim(1),
                cacheOffset: cacheOffset, ropeDelta: ropeDelta)
            let logits = projectLogits(
                model(tokens, inputEmbeddings: nil, positionIds: positionIds, cache: cache))
            return LMOutput(logits: logits, state: state)
        }
        return LMOutput(logits: callAsFunction(tokens, cache: cache), state: state)
    }

    public func prepare(
        _ input: LMInput, cache: [any KVCache], state: LMOutput.State?, prefill: PrefillParameters
    ) throws -> PrepareResult {
        let inputIds =
            input.text.tokens.ndim == 1 ? input.text.tokens[.newAxis, 0...] : input.text.tokens
        let total = inputIds.dim(1)
        guard total > 0 else { return .tokens(input.text) }
        let activeCache: [KVCache]? = cache.isEmpty ? nil : cache

        if input.image != nil || input.video != nil {
            let visionTower = try ensureVisionTowerLoaded()
            let visionDType = visionTower.patchEmbed.proj.weight.dtype
            var mergedEmbeds = model.embedTokens(inputIds)
            var didEncodeVision = false
            if let image = input.image {
                guard let frames = image.frames, !frames.isEmpty else {
                    throw VLMError.imageProcessingFailure("Missing image frame grids.")
                }
                let imageFeatures = visionTower(
                    image.pixels.asType(visionDType), gridTHW: frames
                ).asType(mergedEmbeds.dtype)
                mergedEmbeds = try mergeVisualFeatures(
                    imageFeatures, into: mergedEmbeds, inputIds: inputIds,
                    tokenId: fullConfiguration.imageTokenId)
                didEncodeVision = true
            }
            if let video = input.video {
                guard let frames = video.frames, !frames.isEmpty else {
                    throw VLMError.imageProcessingFailure("Missing video frame grids.")
                }
                let videoFeatures = visionTower(
                    video.pixels.asType(visionDType), gridTHW: frames
                ).asType(mergedEmbeds.dtype)
                mergedEmbeds = try mergeVisualFeatures(
                    videoFeatures, into: mergedEmbeds, inputIds: inputIds,
                    tokenId: fullConfiguration.videoTokenId)
                didEncodeVision = true
            }
            guard didEncodeVision else {
                throw VLMError.imageProcessingFailure("Missing vision pixels or frame grids.")
            }

            let cacheOffset = attentionCacheOffset(in: cache)
            let prevDelta = state?[qwen4RopeDeltasKey].map {
                Int($0.asType(.int32).flattened()[0].item(Int32.self))
            } ?? 0
            let (positionIds, ropeDeltas) = Qwen4MoERopeIndex.compute(
                inputIds: inputIds,
                imageGridTHW: input.image?.frames,
                videoGridTHW: input.video?.frames,
                spatialMergeSize: visionTower.config.spatialMergeSize,
                imageTokenId: fullConfiguration.imageTokenId,
                videoTokenId: fullConfiguration.videoTokenId,
                visionStartTokenId: fullConfiguration.visionStartTokenId,
                attentionMask: nil,
                positionOffset: cacheOffset + prevDelta)

            var streamError: Error?
            let processed = try prefill.forEachChunk(total: total) { range in
                guard streamError == nil else { return }
                _ = model(
                    inputIds[0..., range],
                    inputEmbeddings: mergedEmbeds[0..., range, 0...],
                    positionIds: positionIds[0..., 0..., range],
                    cache: activeCache)
                if let activeCache { asyncEval(activeCache) }
                if let err = consumeStreamingError() { streamError = err }
            }
            if let streamError { throw streamError }
            if processed > 0, let activeCache { eval(activeCache) }
            if let err = consumeStreamingError() { throw err }

            let tailRange = processed ..< total
            let logits = projectLogits(
                model(
                    inputIds[0..., tailRange],
                    inputEmbeddings: mergedEmbeds[0..., tailRange, 0...],
                    positionIds: positionIds[0..., 0..., tailRange],
                    cache: activeCache))
            if let err = consumeStreamingError() { throw err }

            prefill.progress?(total, total)
            var resumeState = LMOutput.State()
            resumeState[qwen4RopeDeltasKey] = ropeDeltas - MLXArray(Int32(cacheOffset))
            return .logits(LMOutput(logits: logits, state: resumeState))
        }

        // Text-only prefill (cold or warm continuation after text or vision turns).
        let textPositionIds: MLXArray? = state?[qwen4RopeDeltasKey].map { ropeDelta in
            makeOffsetPositionIds(
                batch: inputIds.dim(0), seqLen: total,
                cacheOffset: attentionCacheOffset(in: cache), ropeDelta: ropeDelta)
        }
        var tailLogits: MLXArray!
        try withPreparedCache(cache, lengths: input.text.sequenceLengths) {
            var streamError: Error?
            let processed = try prefill.forEachChunk(total: total) { range in
                guard streamError == nil else { return }
                _ = model(
                    inputIds[0..., range],
                    inputEmbeddings: nil,
                    positionIds: textPositionIds?[0..., 0..., range],
                    cache: activeCache)
                if let activeCache { asyncEval(activeCache) }
                if let err = consumeStreamingError() { streamError = err }
            }
            if let streamError { throw streamError }
            if processed > 0, let activeCache { eval(activeCache) }
            if let err = consumeStreamingError() { throw err }

            let tailRange = processed ..< total
            tailLogits = projectLogits(
                model(
                    inputIds[0..., tailRange],
                    inputEmbeddings: nil,
                    positionIds: textPositionIds?[0..., 0..., tailRange],
                    cache: activeCache))
            if let err = consumeStreamingError() { throw err }
        }
        prefill.progress?(total, total)
        return .logits(LMOutput(logits: tailLogits, state: state))
    }

    /// Attention layers keep a `CacheList` of `KVCacheSimple` and `Qwen4MoEIndexerKeyCache`;
    /// linear layers keep deltanet conv and recurrent state, plus PLE conv state and n-gram
    /// history on PLE layers. QSA sparse attention requires full indexer indices, so bounded
    /// `maxKVSize` requests stay on the QSA-compatible caches rather than throwing.
    public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        model.layers.map { layer in
            if layer.isLinear {
                return ArraysCache(size: layer.ple == nil ? 2 : 4)
            }
            return CacheList(KVCacheSimple(), Qwen4MoEIndexerKeyCache())
        }
    }

    // MARK: - Checkpoint loading & sanitization

    public var excludedCheckpointNamespaces: [String] {
        var namespaces = [
            "mtp",
            "model.mtp",
        ]
        if visionTower == nil {
            namespaces.append(contentsOf: [
                "model.visual",
                "model.vision_tower",
                "visual",
                "vision_tower",
            ])
        }
        guard streamer != nil else { return namespaces }

        let prefixes = [
            "model.",
            "model.language_model.",
            "language_model.model.",
            "language_model.",
            "",
        ]
        for layer in 0 ..< configuration.hiddenLayers {
            for prefix in prefixes {
                namespaces.append("\(prefix)layers.\(layer).mlp.switch_mlp")
            }
        }
        for pleLayerId in configuration.pleLayerIds {
            let layer = pleLayerId - 1
            for prefix in prefixes {
                namespaces.append("\(prefix)layers.\(layer).ple.ple_embedding.ngram_embedding")
            }
        }
        return namespaces
    }

    public func sanitize(weights: [String: MLXArray]) throws -> [String: MLXArray] {
        try prepareCheckpoint(.init(weights: weights)).weights
    }

    public func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
        let includeVision = visionTower != nil
        let fold = checkpoint.weights.keys.contains { key in
            key.hasPrefix("model.language_model.")
                || (key.hasPrefix("language_model.") && key.contains(".ngram_embedding.shards."))
        }

        var checkpoint = try checkpoint.mapNames { Self.checkpointName($0, includeVision: includeVision) }
        var weights = filterTiedLMHeadWeights(
            from: checkpoint.weights, tiedWordEmbeddings: configuration.tieWordEmbeddings)

        for key in weights.keys.sorted() {
            guard let value = weights[key] else { continue }

            // Normalize vision patch embedding weight from 5D Conv3d or 2D Linear checkpoint layout.
            if key == "vision_tower.patch_embed.proj.weight", let visionTower {
                weights[key] = Qwen4MoEVisionModel.sanitizePatchEmbedWeight(
                    value, inChannels: visionTower.config.inChannels)
                continue
            }

            // The n-gram hash constants: check them against the config, then drop.
            if Self.ngramConstants.contains(where: { key.hasSuffix($0) }) {
                try checkNGramConstant(key, value: value)
                weights[key] = nil
                continue
            }

            // Fused experts: stack as (E, out, in); gate_up_proj holds gate then up.
            if key.hasSuffix("mlp.experts.gate_up_proj") {
                let base = key.dropLast("experts.gate_up_proj".count)
                let mid = value.dim(-2) / 2
                weights[key] = nil
                weights["\(base)switch_mlp.gate_proj.weight"] = value[.ellipsis, ..<mid, 0...]
                weights["\(base)switch_mlp.up_proj.weight"] = value[.ellipsis, mid..., 0...]
                continue
            }
            if key.hasSuffix("mlp.experts.down_proj") {
                let base = key.dropLast("experts.down_proj".count)
                weights[key] = nil
                weights["\(base)switch_mlp.down_proj.weight"] = value
                continue
            }

            // torch (C, 1, K) to mlx (C, K, 1); a converted weight has shape[1] > 1.
            if key.hasSuffix("conv1d.weight"), value.ndim == 3, value.dim(1) == 1 {
                weights[key] = value.transposed(0, 2, 1)
            }
            if fold, Self.foldOne.contains(where: { key.hasSuffix($0) }) {
                weights[key] = value + MLXArray(1, dtype: value.dtype)
            }
        }

        // Per-expert weights: `mlp.experts.{i}.{gate_proj,up_proj,down_proj}.weight`.
        for layer in 0 ..< configuration.hiddenLayers {
            for proj in ["gate_proj", "up_proj", "down_proj"] {
                let probe = "model.layers.\(layer).mlp.experts.0.\(proj).weight"
                guard weights[probe] != nil else { continue }
                let stacked = try (0 ..< configuration.numExperts).map { expert -> MLXArray in
                    let k = "model.layers.\(layer).mlp.experts.\(expert).\(proj).weight"
                    guard let w = weights.removeValue(forKey: k) else {
                        throw ModelFactoryError.invalidConfiguration("qwen4_moe: missing \(k)")
                    }
                    return w
                }
                weights["model.layers.\(layer).mlp.switch_mlp.\(proj).weight"] =
                    MLX.stacked(stacked, axis: 0)
            }
        }

        // Merge the checkpoint's block inject into the mix down.
        for key in weights.keys.sorted() where key.hasSuffix("block_inject_weight.weight") {
            let prefix = key.dropLast("block_inject_weight.weight".count)
            let down = "\(prefix)input_mix_weight_down"
            let inject = "\(prefix)block_inject_weight"
            try Self.moveQuantization(&checkpoint, from: [down, inject], to: [down])
            Self.mergeLinears(&weights, [down, inject], target: down)
        }

        // Split equal row shards into one table per n-gram head.
        for key in weights.keys.sorted() where key.hasSuffix("ngram_embedding.shards.0.weight") {
            let prefix = String(key.dropLast("shards.0.weight".count))
            let count = weights.keys.filter {
                $0.hasPrefix("\(prefix)shards.") && $0.hasSuffix(".weight")
            }.count
            let sizes = try ngramEmbedding(forKey: key).headVocabSizes
            try Self.moveQuantization(
                &checkpoint, from: (0 ..< count).map { "\(prefix)shards.\($0)" },
                to: sizes.indices.map { "\(prefix)\($0)" })
            for name in ["weight", "scales", "biases"]
            where weights["\(prefix)shards.0.\(name)"] != nil {
                let shards = try (0 ..< count).map { i in
                    guard let shard = weights.removeValue(forKey: "\(prefix)shards.\(i).\(name)")
                    else {
                        throw ModelFactoryError.invalidConfiguration(
                            "qwen4_moe: missing \(prefix)shards.\(i).\(name)")
                    }
                    return shard
                }
                for (h, table) in try Self.splitRows(shards, sizes: sizes).enumerated() {
                    weights["\(prefix)\(h).\(name)"] = table
                }
            }
        }

        // Fail-closed guard: streamed experts and n-gram tables must never leak into resident RAM.
        if streamer != nil {
            let leakedCount = weights.keys.filter {
                $0.contains(".mlp.switch_mlp.") || $0.contains(".ple_embedding.ngram_embedding.")
            }.count
            if leakedCount > 0 {
                throw Qwen4MoEStreamingError.unexpectedResidentWeights(leakedCount)
            }
        }

        checkpoint.weights = weights
        return checkpoint
    }

    private static let foldOne = [
        "q_layernorm.weight", "k_layernorm.weight", "q_norm.weight", "k_norm.weight",
        "hc_norm.weight", "norm_key.weight", "norm_query.weight", "norm_conv.weight",
    ]

    private static let ngramConstants = [
        "ple_embedding.layer_multipliers", "ple_embedding.ngram_heads_vocab_sizes",
        "ple_embedding.ngram_heads_offsets",
    ]

    private static let ngramShardRegex = try! NSRegularExpression(
        pattern: #"\.ngram_embedding\.shard_(\d+)\."#)

    private static func checkpointName(_ name: String, includeVision: Bool) -> String? {
        if name.hasPrefix("mtp.") || name.hasPrefix("model.mtp.") {
            return nil
        }
        let visionPrefixes = ["model.vision_tower.", "model.visual.", "visual.", "vision_tower."]
        if let matched = visionPrefixes.first(where: { name.hasPrefix($0) }) {
            guard includeVision, !name.contains("position_ids") else { return nil }
            return "vision_tower." + name.dropFirst(matched.count)
        }
        var name = name
        if name.hasPrefix("model.language_model.") {
            name = "model." + name.dropFirst("model.language_model.".count)
        } else if name.hasPrefix("language_model.") {
            name.removeFirst("language_model.".count)
        }
        let range = NSRange(name.startIndex..., in: name)
        return ngramShardRegex.stringByReplacingMatches(
            in: name, range: range, withTemplate: ".ngram_embedding.shards.$1.")
    }

    private func ngramEmbedding(forKey key: String) throws -> Qwen4MoENGramEmbedding {
        let index = key.components(separatedBy: ".layers.").dropFirst().first?
            .split(separator: ".").first.flatMap { Int($0) }
        guard let index, model.layers.indices.contains(index),
              let ple = model.layers[index].ple
        else {
            throw ModelFactoryError.invalidConfiguration(
                "qwen4_moe: \(key) is not in a ple_layer_ids layer")
        }
        return ple.pleEmbedding
    }

    private func checkNGramConstant(_ key: String, value: MLXArray) throws {
        let table = try ngramEmbedding(forKey: key)
        let rebuilt = table.rebuiltConstant(String(key.split(separator: ".").last!))!
        if !arrayEqual(rebuilt, value.asType(rebuilt.dtype)).item(Bool.self) {
            throw ModelFactoryError.invalidConfiguration(
                "qwen4_moe: \(key): the n-gram hash constants rebuilt from the config do not "
                    + "match the checkpoint (\(rebuilt.asArray(Int64.self)) vs "
                    + "\(value.asType(.int64).asArray(Int64.self))); check `seed` and the hash "
                    + "parameters")
        }
    }

    private static func moveQuantization(
        _ checkpoint: inout ModelCheckpoint, from sources: [String], to destinations: [String]
    ) throws {
        guard var settings = checkpoint.perLayerQuantization, let first = sources.first else {
            return
        }
        let quantization = settings.quantization(layer: first)
        guard sources.allSatisfy({ settings.quantization(layer: $0) == quantization }) else {
            throw ModelFactoryError.invalidConfiguration(
                "qwen4_moe: \(sources.joined(separator: ", ")) are stored as one layer "
                    + "but quantized differently")
        }
        for source in sources {
            settings.perLayerQuantization[source] = nil
        }
        for destination in destinations {
            settings.perLayerQuantization[destination] = quantization.map { .quantize($0) } ?? .skip
        }
        checkpoint.perLayerQuantization = settings
    }

    private static func mergeLinears(
        _ weights: inout [String: MLXArray], _ parts: [String], target: String
    ) {
        for name in ["weight", "scales", "biases"] {
            let keys = parts.map { "\($0).\(name)" }
            if keys.allSatisfy({ weights[$0] != nil }) {
                weights["\(target).\(name)"] = concatenated(
                    keys.map { weights.removeValue(forKey: $0)! }, axis: -2)
            }
        }
    }

    private static func splitRows(_ shards: [MLXArray], sizes: [Int]) throws -> [MLXArray] {
        let rows = shards[0].dim(0)
        guard sizes.reduce(0, +) <= rows * shards.count else {
            throw ModelFactoryError.invalidConfiguration(
                "qwen4_moe: n-gram shards hold \(rows * shards.count) rows, need \(sizes.reduce(0, +))"
            )
        }
        var tables: [MLXArray] = []
        var start = 0
        for size in sizes {
            let end = start + size
            let first = start / rows
            let last = (end - 1) / rows
            let pieces = (first ... last).map { i in
                shards[i][Swift.max(start - i * rows, 0) ..< Swift.min(end - i * rows, rows)]
            }
            tables.append(concatenated(pieces))
            start = end
        }
        return tables
    }
}

// MARK: - LoRA & Chat conventions

extension Qwen4MoEModel: LoRAModel {
    public var loraLayers: [Module] {
        model.layers
    }
}

extension Qwen4MoEModel {
    public var toolCallFormat: ToolCallFormat? { .xmlFunction }
    public var reasoningConfig: ReasoningConfig? { QwenReasoningProtocol.tagged }
}

// MARK: - Registration & Streaming Load Coordination

private actor Qwen4MoEStreamingLoadGate {
    static let shared = Qwen4MoEStreamingLoadGate()

    private var busy = false
    private var waiters: [CheckedContinuation<Void, Never>] = []
    private static let configLock = NSLock()
    private nonisolated(unsafe) static var activeConfig: Qwen4MoEStreamingConfig?

    func withStreamingConfig<T: Sendable>(
        _ config: Qwen4MoEStreamingConfig?,
        body: () async throws -> T
    ) async throws -> T {
        if busy {
            await withCheckedContinuation { continuation in
                waiters.append(continuation)
            }
        }
        busy = true
        Self.configLock.withLock { Self.activeConfig = config }
        defer {
            Self.configLock.withLock { Self.activeConfig = nil }
            if !waiters.isEmpty {
                let next = waiters.removeFirst()
                next.resume()
            } else {
                busy = false
            }
        }
        return try await body()
    }

    nonisolated static func currentConfig() -> Qwen4MoEStreamingConfig? {
        configLock.withLock { activeConfig }
    }
}

enum Qwen4MoE {
    static let modelTypes = ["qwen4_moe", "qwen4_exp"]

    private static let resolverLock = NSLock()
    private nonisolated(unsafe) static var resolverRegistered = false

    static func isQwen4Config(_ data: Data?) -> Bool {
        guard let data,
              let object = try? JSONSerialization.jsonObject(with: data),
              let dict = object as? [String: Any],
              let type = dict["model_type"] as? String
        else { return false }
        return modelTypes.contains(type)
    }

    static func withStreamingLoad<T: Sendable>(
        _ config: Qwen4MoEStreamingConfig?,
        body: () async throws -> T
    ) async throws -> T {
        try await Qwen4MoEStreamingLoadGate.shared.withStreamingConfig(config, body: body)
    }

    /// Registers `qwen4_moe` and `qwen4_exp` in VLM/LLM model registries along with
    /// `Qwen4MoEProcessor` and `Qwen4MoEProcessorLoadingResolver`. Idempotent.
    static func register() async {
        for type in modelTypes {
            await VLMTypeRegistry.shared.registerModelType(type) { data in
                let config = try JSONDecoder.json5().decode(Qwen4MoEConfiguration.self, from: data)
                try config.validateModelConfiguration()
                return try Qwen4MoEModel(config, streaming: Qwen4MoEStreamingLoadGate.currentConfig())
            }
            await LLMTypeRegistry.shared.registerModelType(type) { data in
                let config = try JSONDecoder.json5().decode(Qwen4MoEConfiguration.self, from: data)
                try config.validateModelConfiguration()
                return try Qwen4MoEModel(config, streaming: Qwen4MoEStreamingLoadGate.currentConfig())
            }
        }
        await VLMProcessorTypeRegistry.shared.registerProcessorType("Qwen4MoEProcessor") {
            data, tokenizer in
            let configuration = try JSONDecoder.json5().decode(
                Qwen4MoEProcessorConfiguration.self, from: data)
            return Qwen4MoEProcessor(configuration, tokenizer: tokenizer)
        }
        let shouldRegisterResolver = resolverLock.withLock {
            guard !resolverRegistered else { return false }
            resolverRegistered = true
            return true
        }
        if shouldRegisterResolver {
            VLMProcessorLoadingRegistry.shared.register(Qwen4MoEProcessorLoadingResolver())
        }
    }
}
