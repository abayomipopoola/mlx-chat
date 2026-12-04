import Foundation
import Testing
@testable import MLXChat

private final class BlockingLocalEngine: ChatEngine, @unchecked Sendable {
    let id: String
    var isLoaded: Bool
    private let loadBlock: (@Sendable (@escaping @Sendable (Double) -> Void) async throws -> Void)?

    init(
        id: String,
        isLoaded: Bool = false,
        loadBlock: (@Sendable (@escaping @Sendable (Double) -> Void) async throws -> Void)? = nil
    ) {
        self.id = id
        self.isLoaded = isLoaded
        self.loadBlock = loadBlock
    }

    func load(progress: @escaping @Sendable (Double) -> Void) async throws {
        if let loadBlock {
            try await loadBlock(progress)
        }
        isLoaded = true
    }

    func unload() {
        isLoaded = false
    }

    func stream(
        history: [EngineMessage],
        systemPrompt: String,
        temperature: Double,
        conversationID: UUID
    ) -> AsyncThrowingStream<EngineEvent, Error> {
        AsyncThrowingStream { continuation in
            continuation.yield(.completed(tokensPerSecond: nil))
            continuation.finish()
        }
    }
}

private actor LoadGate {
    private var opened = false
    private var waiters: [CheckedContinuation<Void, Never>] = []

    func wait() async {
        if opened { return }
        await withCheckedContinuation { continuation in
            if opened {
                continuation.resume()
            } else {
                waiters.append(continuation)
            }
        }
    }

    func open() {
        opened = true
        let pending = waiters
        waiters.removeAll()
        for waiter in pending {
            waiter.resume()
        }
    }
}

@Suite(.serialized)
struct StateMachineRegressionTests {

    // MARK: - M02: EngineRuntime

    @MainActor
    @Test("M02: Synchronous unknown-model rejection does not invalidate an in-flight load token")
    func syncRejectionDoesNotInvalidateInFlightLoad() async throws {
        let store = ModelStore()
        let modelA = ModelCatalog.importedModel(repoID: "sm-reg/model-a")
        store.registerCustomModelForTesting(modelA)
        store.isAvailableOverride = { $0 == modelA.id }

        let enteredLoad = LoadGate()
        let releaseLoad = LoadGate()
        let runtime = EngineRuntime(modelStore: store)
        runtime.localEngineFactory = { model in
            BlockingLocalEngine(id: model.id, isLoaded: false) { progress in
                await enteredLoad.open()
                await releaseLoad.wait()
                progress(0.5)
            }
        }

        let loadTask = Task { @MainActor in
            try await runtime.engine(for: modelA.id)
        }

        await enteredLoad.wait()
        #expect(runtime.state == .loading(id: modelA.id, fraction: 0))

        // Synchronous early rejection must not bump activeRequestToken or strand state.
        var threwUnknown = false
        do {
            _ = try await runtime.engine(for: "sm-reg/does-not-exist")
        } catch EngineError.generationFailed {
            threwUnknown = true
        }
        #expect(threwUnknown)
        #expect(runtime.state == .loading(id: modelA.id, fraction: 0))

        if !AppleIntelligenceEngine.isAvailable {
            var threwAI = false
            do {
                _ = try await runtime.engine(for: appleIntelligenceEngineID)
            } catch EngineError.unavailable {
                threwAI = true
            }
            #expect(threwAI)
            #expect(runtime.state == .loading(id: modelA.id, fraction: 0))
        }

        await releaseLoad.open()
        let resolved = try await loadTask.value
        #expect(resolved.id == modelA.id)
        #expect(runtime.state == .ready(id: modelA.id))
    }

    @MainActor
    @Test("M02: loadDidSucceed does not downgrade .generating back to .ready")
    func loadDidSucceedPreservesGeneratingState() throws {
        let store = ModelStore()
        let modelA = ModelCatalog.importedModel(repoID: "sm-reg/gen-a")
        store.registerCustomModelForTesting(modelA)

        let runtime = EngineRuntime(modelStore: store)
        let engine = BlockingLocalEngine(id: modelA.id, isLoaded: true)
        runtime.installSlot(engine)
        try runtime.loadDidSucceed(engine, id: modelA.id)
        runtime.beginGenerating(id: modelA.id)
        #expect(runtime.state == .generating(id: modelA.id))

        try runtime.loadDidSucceed(engine, id: modelA.id)
        #expect(runtime.state == .generating(id: modelA.id))
    }

    @MainActor
    @Test("M02: modelDeleted refuses to unload an actively generating model")
    func modelDeletedRespectsIsGenerating() throws {
        let store = ModelStore()
        let modelA = ModelCatalog.importedModel(repoID: "sm-reg/del-a")
        store.registerCustomModelForTesting(modelA)

        let runtime = EngineRuntime(modelStore: store)
        let engine = BlockingLocalEngine(id: modelA.id, isLoaded: true)
        runtime.installSlot(engine)
        try runtime.loadDidSucceed(engine, id: modelA.id)
        runtime.beginGenerating(id: modelA.id)

        runtime.modelDeleted(modelA.id)
        #expect(runtime.state == .generating(id: modelA.id))
        #expect(engine.isLoaded)

        runtime.endGenerating()
        runtime.modelDeleted(modelA.id)
        #expect(runtime.state == .empty)
        #expect(!engine.isLoaded)
    }

    // MARK: - M03: MLXEngine.SessionConfigKey

    @Test("M03: SessionConfigKey distinguishes thinkingEnabled on vs off")
    func sessionConfigKeyDistinguishesThinkingEnabled() {
        let keyOn = MLXEngine.SessionConfigKey(
            systemPrompt: "sys",
            kvCache: nil,
            maxKVSize: nil,
            prefillStepSize: nil,
            speculativeID: nil,
            thinkingEnabled: true)
        let keyOff = MLXEngine.SessionConfigKey(
            systemPrompt: "sys",
            kvCache: nil,
            maxKVSize: nil,
            prefillStepSize: nil,
            speculativeID: nil,
            thinkingEnabled: false)
        let keyDefault = MLXEngine.SessionConfigKey(
            systemPrompt: "sys",
            kvCache: nil,
            maxKVSize: nil,
            prefillStepSize: nil,
            speculativeID: nil)

        #expect(keyOn != keyOff)
        #expect(keyDefault == keyOn)
    }

    // MARK: - M03: InklingFrameSanitizer.flushOnCancel

    @Test("M03: InklingFrameSanitizer.flushOnCancel preserves safe text and drops partial markers")
    func inklingFrameSanitizerFlushOnCancel() {
        var sanitizer = InklingFrameSanitizer()
        #expect(sanitizer.consume("Hello <|content") == "Hello ")
        #expect(sanitizer.flushOnCancel() == "")
        #expect(sanitizer.finish() == "")

        var angleSanitizer = InklingFrameSanitizer()
        #expect(angleSanitizer.consume("a + b <") == "a + b ")
        #expect(angleSanitizer.flushOnCancel() == "")
        #expect(angleSanitizer.finish() == "")

        var literalSanitizer = InklingFrameSanitizer()
        #expect(literalSanitizer.consume("keep <|literal text") == "keep <|literal text")
        #expect(literalSanitizer.flushOnCancel() == "")
    }

    // MARK: - M04: StreamedMoEEventRouter

    @Test("M04: StreamedMoEEventRouter clears awaitingThoughtClose after text-based close")
    func streamedMoERouterClearsAwaitingCloseAfterTextClose() {
        var router = StreamedMoEEventRouter(
            thinkingConfig: .thinkTags(startsInside: true, toggleable: true),
            thinkingEnabled: true,
            thoughtCloseID: 42)
        var thinking = ""
        var content = ""
        let emit: (EngineEvent) -> Void = { event in
            switch event {
            case .thinkingDelta(let text): thinking += text
            case .delta(let text): content += text
            default: break
            }
        }

        router.consume(tokenID: 1, delta: "plan</think>answer", emit: emit)
        // A later close token ID must NOT synthesize a stray `</think>` into content.
        router.consume(tokenID: 42, delta: "", emit: emit)
        router.consume(tokenID: 2, delta: "!", emit: emit)
        router.finish(emit: emit)

        #expect(thinking == "plan")
        #expect(content == "answer!")
        #expect(!content.contains("</think>"))
    }

    // MARK: - M08: ModelStore.managedStreamedInstallState

    @Test("M08: managedStreamedInstallState requires both partial directory and checkpoint for .resumable")
    func managedStreamedInstallStateRequiresBothPartialAndCheckpoint() {
        #expect(ModelStore.managedStreamedInstallState(
            finalDirectoryExists: false,
            partialDirectoryExists: true,
            checkpointExists: false) == .none)
        #expect(ModelStore.managedStreamedInstallState(
            finalDirectoryExists: false,
            partialDirectoryExists: false,
            checkpointExists: true) == .none)
        #expect(ModelStore.managedStreamedInstallState(
            finalDirectoryExists: false,
            partialDirectoryExists: true,
            checkpointExists: true) == .resumable)
        #expect(ModelStore.managedStreamedInstallState(
            finalDirectoryExists: true,
            partialDirectoryExists: false,
            checkpointExists: false) == .complete)
    }

    // MARK: - M11: ModelWeightNormalizer

    @Test("M11: ModelWeightNormalizer repairs index.json even when shard headers are already normalized")
    func normalizerRepairsIndexEvenWhenShardsAlreadyNormalized() throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("mlxchat-sm-norm-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.trashItem(at: dir, resultingItemURL: nil) }

        let config = Data(#"{"model_type":"lfm2","block_ff_dim":64}"#.utf8)
        try config.write(to: dir.appendingPathComponent("config.json"))

        // Already-normalized safetensors shard (no `language_model.` prefix).
        let headerJSON = Data(#"{"model.embed_tokens.weight":{"dtype":"F16","shape":[1,1],"data_offsets":[0,2]}}"#.utf8)
        var headerLen = UInt64(headerJSON.count).littleEndian
        var shardData = Data(bytes: &headerLen, count: 8)
        shardData.append(headerJSON)
        shardData.append(Data([0, 0]))
        try shardData.write(to: dir.appendingPathComponent("model-00001-of-00001.safetensors"))

        // Stale un-normalized index from an interrupted prior run.
        let indexJSON = Data(#"{"weight_map":{"language_model.model.embed_tokens.weight":"model-00001-of-00001.safetensors"}}"#.utf8)
        let indexURL = dir.appendingPathComponent("model.safetensors.index.json")
        try indexJSON.write(to: indexURL)

        try ModelWeightNormalizer.normalizeIfNeeded(in: dir)

        let repairedText = try String(contentsOf: indexURL, encoding: .utf8)
        #expect(repairedText.contains("\"model.embed_tokens.weight\""))
        #expect(!repairedText.contains("language_model."))
    }

    // MARK: - M13: MessageSegmenter & MathPreprocessor

    @Test("M13: MessageSegmenter closes CRLF fences and rejects 4-space-indented closing fences")
    func messageSegmenterCRLFAndClosingIndent() throws {
        let crlf = "Intro\r\n```html\r\n<p>hi</p>\r\n```\r\nOutro"
        let crlfBlocks = MessageSegmenter.segment(crlf)
        #expect(crlfBlocks.count == 3)
        guard case .artifact(let htmlArtifact) = crlfBlocks[1] else {
            Issue.record("Expected HTML artifact in middle block")
            return
        }
        #expect(htmlArtifact.kind == .html)
        #expect(htmlArtifact.isComplete)

        let fourSpaceClose = "```html\n<p>hi</p>\n    ```\nstill inside\n```"
        let indentBlocks = MessageSegmenter.segment(fourSpaceClose)
        #expect(indentBlocks.count == 1)
        guard case .artifact(let indentedArtifact) = indentBlocks[0] else {
            Issue.record("Expected single HTML artifact")
            return
        }
        #expect(indentedArtifact.isComplete)
        #expect(indentedArtifact.content.contains("still inside"))

        let unclosedFourSpace = "```html\n<p>hi</p>\n    ```"
        let unclosedBlocks = MessageSegmenter.segment(unclosedFourSpace)
        guard case .artifact(let unclosedArtifact) = unclosedBlocks.first else {
            Issue.record("Expected unclosed HTML artifact")
            return
        }
        #expect(!unclosedArtifact.isComplete)
    }

    @Test("M13: MathPreprocessor does not rewrite ```latex nested inside a 4-backtick code fence")
    func mathPreprocessorPreservesNestedMathFenceInsideOuterFence() {
        let nested = """
            ````markdown
            ```latex
            x^2 + 1
            ```
            ````
            """
        let output = MathPreprocessor.preprocess(nested)
        #expect(output == nested)
        #expect(!output.contains("swiftmath://"))

        let topLevel = """
            ```latex
            x^2 + 1
            ```
            """
        let converted = MathPreprocessor.preprocess(topLevel)
        #expect(converted.contains("swiftmath://d/"))
    }
}
