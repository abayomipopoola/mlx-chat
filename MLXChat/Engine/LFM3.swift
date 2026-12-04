import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

/// Text-only wrapper for `lfm3_omni` checkpoints, reusing upstream `MLXLLM.LFM3Model`
/// and `MLXLMCommon.LFM3Configuration` while disabling reasoning (`reasoningConfig = nil`),
/// because LFM3-Omni is a non-reasoning model. Plain `lfm3` stays on upstream's built-in
/// registration.
final class LFM3OmniModel: Module, LLMModel, KVCacheDimensionProvider, LoRAModel {
    @ModuleInfo(key: "language_model") var languageModel: MLXLLM.LFM3Model

    var vocabularySize: Int { languageModel.vocabularySize }
    var kvHeads: [Int] { languageModel.kvHeads }
    var loraLayers: [Module] { languageModel.loraLayers }
    var toolCallFormat: ToolCallFormat? { languageModel.toolCallFormat }
    var reasoningConfig: ReasoningConfig? { nil }

    init(_ args: MLXLMCommon.LFM3Configuration) {
        _languageModel.wrappedValue = MLXLLM.LFM3Model(args)
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        languageModel(inputs, cache: cache)
    }

    func nextTokenLogits(
        _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
    ) -> LMOutput {
        languageModel.nextTokenLogits(input, cache: cache, state: state)
    }

    func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
        let prepared = try languageModel.prepareCheckpoint(checkpoint)
        return try prepared.mapNames { "language_model." + $0 }
    }

    func sanitize(weights: [String: MLXArray]) throws -> [String: MLXArray] {
        try prepareCheckpoint(.init(weights: weights)).weights
    }

    func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        try languageModel.newCache(parameters: parameters)
    }

    func validate(tokenizer: any Tokenizer) throws {
        try languageModel.validate(tokenizer: tokenizer)
    }
}

/// Text chat for `lfm3_omni` checkpoints. Plain `lfm3` uses upstream `MLXLLM.LFM3Model`.
enum LFM3 {
    private struct OmniConfigWrapper: Decodable {
        let textConfig: MLXLMCommon.LFM3Configuration?
        enum CodingKeys: String, CodingKey { case textConfig = "text_config" }
    }

    static func decodeOmniConfiguration(from data: Data) throws -> MLXLMCommon.LFM3Configuration {
        let decoder = JSONDecoder.json5()
        if let text = try decoder.decode(OmniConfigWrapper.self, from: data).textConfig {
            return text
        }
        return try decoder.decode(MLXLMCommon.LFM3Configuration.self, from: data)
    }

    /// Registers `lfm3_omni` in the LLM factory. Idempotent; call before any load.
    static func register() async {
        await LLMTypeRegistry.shared.registerModelType("lfm3_omni") { data in
            LFM3OmniModel(try decodeOmniConfiguration(from: data))
        }
    }
}
