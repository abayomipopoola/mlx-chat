import Foundation
import Testing
import TurboFieldfare
@testable import MLXChat

@Suite struct StreamedMoETests {
    @Test func runtimeSettingsOfferIndependentValidatedChoices() throws {
        #expect(StreamedMoERuntimeSettings.allowedContextTokens == [
            4_096, 8_192, 16_384, 32_768,
        ])
        #expect(StreamedMoERuntimeSettings.allowedExpertCacheSlots == [8, 16, 24, 32])

        let balanced = StreamedMoERuntimeSettings(
            contextTokens: 16_384,
            expertCacheSlots: 24)
        #expect(balanced.contextTokens == 16_384)
        #expect(balanced.expertCacheSlots == 24)

        let invalid = StreamedMoERuntimeSettings(
            contextTokens: 1_024,
            expertCacheSlots: 12)
        #expect(invalid.contextTokens == Keys.Defaults.streamedModelContextTokens)
        #expect(invalid.expertCacheSlots == Keys.Defaults.streamedModelExpertCacheSlots)
    }

    @Test func runtimeSettingsReadBothPersistedValuesIndependently() throws {
        let defaults = try #require(UserDefaults(
            suiteName: "org.mlxchat.tests.streamed-runtime-settings"))
        defaults.set(32_768, forKey: Keys.streamedModelContextTokens)
        defaults.set(8, forKey: Keys.streamedModelExpertCacheSlots)

        let settings = StreamedMoERuntimeSettings.current(defaults: defaults)

        #expect(settings.contextTokens == 32_768)
        #expect(settings.expertCacheSlots == 8)
    }

    @Test func installRequiresLocalTokenizerSidecars() {
        #expect(StreamedMoEInstall.requiredTokenizerPaths == [
            "tokenizer/config.json",
            "tokenizer/tokenizer.json",
            "tokenizer/tokenizer_config.json",
        ])
    }

    @Test func ssdOptionIsAvailableForAllPinnedMoESources() {
        #expect(StreamedMoEInstall.variants.count == 6)
        for variant in StreamedMoEInstall.variants {
            #expect(StreamedMoEInstall.supportsSSDStreaming(
                sourceModelID: variant.sourceRepoID))
            #expect(StreamedMoEInstall.variant(
                forStreamedModelID: variant.modelID) == variant)
            #expect(variant.modelID != variant.sourceRepoID)
            let modes = ModelDownloadMode.availableModes(for: variant.sourceRepoID)
            if variant.architecture == .flint {
                #expect(modes == [.ssdStreamed])
            } else {
                #expect(modes == [.mlx, .ssdStreamed])
            }
        }
        #expect(!StreamedMoEInstall.supportsSSDStreaming(
            sourceModelID: "mlx-community/gemma-4-12B-it-4bit"))
        #expect(StreamedMoEInstall.standard.managedDirectory.lastPathComponent
            == "Gemma4-26B-A4B.gturbo")
        #expect(StreamedMoEInstall.qat.managedDirectory.lastPathComponent
            == "Gemma4-26B-A4B-QAT.gturbo")
        #expect(StreamedMoEInstall.qwen36.managedDirectory.lastPathComponent
            == "Qwen3.6-35B-A3B.gturbo")
        #expect(StreamedMoEInstall.qwen36.architecture == .qwen36)
        #expect(StreamedMoEInstall.qwen36.helperModelArgument == "qwen36")
        #expect(StreamedMoEInstall.ornith15.managedDirectory.lastPathComponent
            == "Ornith-1.5-35B-A3B.gturbo")
        #expect(StreamedMoEInstall.ornith15.architecture == .qwen36)
        #expect(StreamedMoEInstall.ornith15.helperModelArgument == "ornith15")
        #expect(StreamedMoEInstall.lfm25.managedDirectory.lastPathComponent
            == "LFM2.5-24B-A2B.gturbo")
        #expect(StreamedMoEInstall.lfm25.architecture == .lfm2moe)
        #expect(StreamedMoEInstall.lfm25.helperModelArgument == "lfm25")
        #expect(!StreamedMoEInstall.lfm25.architecture.thinkingIsOptional)
        #expect(StreamedMoEInstall.flint.architecture == .flint)
        #expect(StreamedMoEInstall.flint.helperModelArgument == "flint")
        #expect(!StreamedMoEInstall.flint.architecture.thinkingIsOptional)
        #expect(!StreamedMoEInstall.supportsSSDStreaming(
            sourceModelID: "LiquidAI/LFM2.5-2.6B-MLX"))
        #expect(ModelDownloadMode.defaultMode == .mlx)
        #expect(ModelDownloadMode.availableModes(
            for: "mlx-community/gemma-4-12B-it-4bit") == [.mlx])
        // Ornith-1.5-9B is a dense Qwen 3.5 checkpoint. SSD streaming is pinned
        // to Gemma 4 26B-A4B, Qwen3.6 35B-A3B, and Ornith 1.5 35B-A3B.
        #expect(!StreamedMoEInstall.supportsSSDStreaming(
            sourceModelID: "ornith-ai/Ornith-1.5-9B-MLX-4bit"))
        #expect(ModelDownloadMode.availableModes(
            for: "ornith-ai/Ornith-1.5-9B-MLX-4bit") == [.mlx])
        #expect(StreamedMoEInstall.supportsSSDStreaming(
            sourceModelID: "ornith-ai/Ornith-1.5-35B-A3B-MLX-4bit"))
        #expect(ModelDownloadMode.availableModes(
            for: "ornith-ai/Ornith-1.5-35B-A3B-MLX-4bit") == [.mlx, .ssdStreamed])
    }

    @Test func streamedRemovalKeepsExternalFoldersButOwnsManagedArtifacts() {
        let managed = URL(
            fileURLWithPath: "/private/tmp/mlxchat-tests/Managed.gturbo",
            isDirectory: true)
        let external = URL(
            fileURLWithPath: "/private/tmp/mlxchat-tests/External.gturbo",
            isDirectory: true)

        #expect(ModelStore.streamedModelRemovalKind(
            registeredDirectory: managed,
            managedDirectory: managed,
            managedArtifactsExist: true) == .managed)
        #expect(ModelStore.streamedModelRemovalKind(
            registeredDirectory: external,
            managedDirectory: managed,
            managedArtifactsExist: true) == .external)
        #expect(ModelStore.streamedModelRemovalKind(
            registeredDirectory: nil,
            managedDirectory: managed,
            managedArtifactsExist: true) == .managed)
        #expect(ModelStore.streamedModelRemovalKind(
            registeredDirectory: nil,
            managedDirectory: managed,
            managedArtifactsExist: false) == nil)
    }

    @Test func managedRemovalMovesOnlyExistingArtifactsInSafeOrder() throws {
        let variant = StreamedMoEInstall.standard
        let artifacts = variant.managedInstallArtifactURLs
        let skipped = artifacts[1]
        var moved: [URL] = []

        try ModelStore.moveExistingManagedArtifactsToTrash(
            artifacts,
            fileExists: { $0 != skipped.path },
            moveToTrash: { moved.append($0) })

        let companion = try VisionPackLocation.companionURL(
            forTextModel: variant.managedDirectory)
        let companionPaths = StreamedModelInstallPaths(finalDirectory: companion)
        #expect(artifacts == [
            variant.managedInstallPaths.checkpointFile,
            variant.managedInstallPaths.partialDirectory,
            companionPaths.checkpointFile,
            companionPaths.partialDirectory,
            variant.managedDirectory,
            companion,
        ])
        #expect(moved == [
            artifacts[0], artifacts[2], artifacts[3], artifacts[4], artifacts[5],
        ])
        #expect(moved.last == companion)
    }

    @Test func managedRemovalIncludesCompanionArtifactsWhenPresent() throws {
        let variant = StreamedMoEInstall.qat
        let companion = try VisionPackLocation.companionURL(
            forTextModel: variant.managedDirectory)
        let companionPaths = StreamedModelInstallPaths(finalDirectory: companion)
        let present: Set<String> = [
            variant.managedInstallPaths.checkpointFile.path,
            companionPaths.checkpointFile.path,
            companion.path,
        ]
        var moved: [URL] = []

        try ModelStore.moveExistingManagedArtifactsToTrash(
            variant.managedInstallArtifactURLs,
            fileExists: { present.contains($0) },
            moveToTrash: { moved.append($0) })

        #expect(moved == [
            variant.managedInstallPaths.checkpointFile,
            companionPaths.checkpointFile,
            companion,
        ])
        #expect(moved.last == companion)
    }

    @Test func managedRemovalIsUnchangedWhenCompanionIsAbsent() throws {
        let variant = StreamedMoEInstall.qat
        let text = variant.managedInstallPaths
        let present: Set<String> = [text.checkpointFile.path, text.finalDirectory.path]
        var moved: [URL] = []

        try ModelStore.moveExistingManagedArtifactsToTrash(
            variant.managedInstallArtifactURLs,
            fileExists: { present.contains($0) },
            moveToTrash: { moved.append($0) })

        #expect(moved == [text.checkpointFile, text.finalDirectory])
        #expect(moved.last == variant.managedDirectory)
    }

    @Test func managedRemovalTrashesSidecarsBeforeFinalDirectories() throws {
        let variant = StreamedMoEInstall.standard
        let artifacts = variant.managedInstallArtifactURLs
        var moved: [URL] = []

        try ModelStore.moveExistingManagedArtifactsToTrash(
            artifacts,
            fileExists: { _ in true },
            moveToTrash: { moved.append($0) })

        let finals = Set([
            variant.managedDirectory.path,
            try VisionPackLocation.companionURL(
                forTextModel: variant.managedDirectory).path,
        ])
        let lastSidecarIndex = moved.lastIndex(where: { !finals.contains($0.path) })
        let firstFinalIndex = moved.firstIndex(where: { finals.contains($0.path) })
        #expect(lastSidecarIndex != nil)
        #expect(firstFinalIndex != nil)
        #expect(lastSidecarIndex! < firstFinalIndex!)
        #expect(Set(moved.suffix(2).map(\.path)) == finals)
    }

    @Test func qwenAndOrnithRemovalListsStayTextOnlyEvenWithAFakeCompanion() throws {
        for variant in [StreamedMoEInstall.qwen36, StreamedMoEInstall.ornith15] {
            #expect(variant.managedInstallArtifactURLs == [
                variant.managedInstallPaths.checkpointFile,
                variant.managedInstallPaths.partialDirectory,
                variant.managedDirectory,
            ])
            #expect(variant.companionDirectory == nil)
            #expect(!variant.needsVisionCompanion)
        }
    }

    @Test func managedInstallStateDistinguishesCompleteAndResumableFiles() {
        #expect(ModelStore.managedStreamedInstallState(
            finalDirectoryExists: false,
            partialDirectoryExists: false,
            checkpointExists: false) == .none)
        #expect(ModelStore.managedStreamedInstallState(
            finalDirectoryExists: false,
            partialDirectoryExists: true,
            checkpointExists: true) == .resumable)
        #expect(ModelStore.managedStreamedInstallState(
            finalDirectoryExists: true,
            partialDirectoryExists: true,
            checkpointExists: true) == .complete)

        let paths = StreamedMoEInstall.standard.managedInstallPaths
        #expect(paths.removableArtifacts == [
            paths.checkpointFile,
            paths.partialDirectory,
            paths.finalDirectory,
        ])
    }

    @Test func visionHelperArgumentsUseWriteVisionMode() throws {
        let text = URL(fileURLWithPath: "/tmp/Gemma4-26B-A4B-QAT.gturbo")
        let companion = try VisionPackLocation.companionURL(forTextModel: text)
        let arguments = StreamedModelInstaller.visionInstallArguments(
            variant: StreamedMoEInstall.qat,
            textDirectory: text,
            companionDirectory: companion)
        #expect(arguments.contains("--write-vision"))
        #expect(arguments.contains("--text-model"))
        #expect(arguments.contains(text.path))
        #expect(arguments.contains("--output"))
        #expect(arguments.contains(companion.path))
        #expect(arguments.contains("gemma4-qat"))
        #expect(companion.lastPathComponent == "Gemma4-26B-A4B-QAT.vision.gturbo")
    }

    @Test func bundledInstallerIsEmbeddedAndRunnable() throws {
        let helper = try #require(StreamedModelInstaller.bundledHelperURL())
        #expect(FileManager.default.isExecutableFile(atPath: helper.path))

        let process = Process()
        let output = Pipe()
        process.executableURL = helper
        process.arguments = ["--help"]
        process.standardOutput = output
        try process.run()
        process.waitUntilExit()

        let text = String(
            decoding: output.fileHandleForReading.readDataToEndOfFile(),
            as: UTF8.self)
        #expect(process.terminationStatus == 0)
        #expect(text.contains("--model <gemma4|gemma4-qat|qwen36|ornith15|lfm25|flint>"))
        #expect(text.contains("--dry-run"))
        #expect(text.contains("--write-vision"))
        #expect(text.contains("--text-model <text.gturbo>"))
        #expect(text.contains("--output <name.vision.gturbo>"))
        #expect(text.contains("--model <gemma4|gemma4-qat>"))
        #expect(text.contains("[--overwrite] [--resume]"))
        #expect(text.contains("Vision-write mode"))
    }

    @Test func installerProgressReadsResumableCheckpoint() throws {
        let data = try JSONSerialization.data(withJSONObject: [
            "totalSourceBytes": 1_000,
            "completedRanges": [
                ["sourceBytes": 200],
                ["sourceBytes": 300],
            ],
        ])
        let progress = try #require(StreamedModelInstaller.checkpointProgress(data: data))
        #expect(progress.phase == .downloading)
        #expect(progress.fraction == 0.5)
        #expect(progress.downloadedBytes == 500)
        #expect(progress.totalBytes == 1_000)
    }

    @Test func promptRendersSystemAndMultiTurnHistory() {
        let prompt = StreamedMoEPrompt.renderGemmaThinkingPrompt(
            history: [
                EngineMessage(role: .user, text: " First question "),
                EngineMessage(role: .assistant, text: " First answer "),
                EngineMessage(role: .user, text: " Follow-up "),
            ],
            systemPrompt: " Be concise. ")

        #expect(prompt == """
            <bos><|turn>system
            <|think|>
            Be concise.<turn|>
            <|turn>user
            First question<turn|>
            <|turn>model
            First answer<turn|>
            <|turn>user
            Follow-up<turn|>
            <|turn>model
            <|channel>thought
            """ + "\n")
    }

    @Test func thinkingPromptStartsInsideThoughtChannel() {
        let prompt = StreamedMoEPrompt.renderGemmaThinkingPrompt(
            history: [EngineMessage(role: .user, text: "Question")],
            systemPrompt: "Be accurate.")

        #expect(prompt.contains("<|turn>system\n<|think|>\nBe accurate.<turn|>"))
        #expect(prompt.hasSuffix("<|turn>model\n<|channel>thought\n"))
        #expect(!prompt.hasSuffix("<channel|>"))
    }

    @Test func qwenThinkingPromptUsesChatMLAndStartsInsideThinkSpan() {
        let prompt = StreamedMoEPrompt.renderChatMLThinkingPrompt(
            history: [
                EngineMessage(role: .user, text: " First question "),
                EngineMessage(role: .assistant, text: " First answer "),
                EngineMessage(role: .user, text: " Follow-up "),
            ],
            systemPrompt: " Be concise. ")

        #expect(prompt == """
            <|im_start|>system
            Be concise.<|im_end|>
            <|im_start|>user
            First question<|im_end|>
            <|im_start|>assistant
            First answer<|im_end|>
            <|im_start|>user
            Follow-up<|im_end|>
            <|im_start|>assistant
            <think>
            """ + "\n")
        #expect(!prompt.hasSuffix("</think>"))
    }

    @Test func flintPromptUsesRoleMarkersAndDoesNotOpenAThought() {
        let prompt = GFTokenizer.flintPrompt(
            turns: [
                ("user", " First question "),
                ("assistant", "First answer"),
                ("user", "Follow-up"),
            ],
            system: " Be concise. ")
        #expect(prompt == "<|system|>Be concise.<|user|>First question<|assistant|>First answer<|user|>Follow-up<|assistant|>")
        #expect(!prompt.contains("<think>"))
    }

    @Test func flintMultiTurnPromptMatchesTurnOnePrefixByteForByte() {
        let turn1 = GFTokenizer.flintPrompt(
            turns: [("user", "First question")],
            system: "Be concise.")
        let generatedAnswer = "First answer"
        let turn2 = GFTokenizer.flintPrompt(
            turns: [
                ("user", "First question"),
                ("assistant", "  First answer\n"),
                ("user", "Follow-up"),
            ],
            system: "Be concise.")

        let turn1WithAnswer = turn1 + generatedAnswer
        #expect(turn2.hasPrefix(turn1WithAnswer))
        #expect(turn2 == turn1WithAnswer + "<|user|>Follow-up<|assistant|>")
    }

    @Test func lfmThinkingPromptStartsWithBOSAndMatchesLFMGenerationPrompt() {
        let prompt = StreamedMoEPrompt.renderChatMLThinkingPrompt(
            history: [EngineMessage(role: .user, text: " Hi ")],
            systemPrompt: "Be brief.",
            family: .lfm)

        #expect(prompt == """
            <|startoftext|><|im_start|>system
            Be brief.<|im_end|>
            <|im_start|>user
            Hi<|im_end|>
            <|im_start|>assistant
            <think>
            """)
    }

    @Test func strippedChannelEndTokenStillSeparatesThoughtFromAnswer() {
        let channelEndID: Int32 = 101
        let fencedHTML = """
            ```html
            <style>.board { display: grid; }</style>
            <div class="board"></div>
            <script>document.querySelector('.board')</script>
            ```
            """
        var router = StreamedMoEEventRouter(
            thinkingConfig: .gemmaChannel,
            thinkingEnabled: true,
            thoughtCloseID: channelEndID)
        var thinking = ""
        var content = ""
        var reclassified = false

        func collect(_ event: EngineEvent) {
            switch event {
            case .thinkingDelta(let delta): thinking += delta
            case .delta(let delta): content += delta
            case .thinkingReclassified: reclassified = true
            case .prefill: break
            case .completed: break
            }
        }

        router.consume(tokenID: 1, delta: "Check distance and conditions.", emit: collect)
        // GFDetokenizer uses skipSpecialTokens=true, so the token's text delta
        // is empty even though its ID marks the end of the thought channel.
        router.consume(tokenID: channelEndID, delta: "", emit: collect)
        router.consume(tokenID: 2, delta: fencedHTML, emit: collect)
        router.finish(emit: collect)

        #expect(thinking == "Check distance and conditions.")
        #expect(content == fencedHTML)
        #expect(!reclassified)
    }

    @Test func channelEndTokenRemainsHiddenWhenThinkingIsOff() {
        let channelEndID: Int32 = 101
        var router = StreamedMoEEventRouter(
            thinkingConfig: .gemmaChannel,
            thinkingEnabled: false,
            thoughtCloseID: channelEndID)
        var content = ""

        func collect(_ event: EngineEvent) {
            if case .delta(let delta) = event { content += delta }
        }

        router.consume(tokenID: channelEndID, delta: "", emit: collect)
        router.consume(tokenID: 2, delta: "Direct answer.", emit: collect)
        router.finish(emit: collect)

        #expect(content == "Direct answer.")
    }

    @Test func strippedQwenThinkEndStillSeparatesThoughtFromAnswer() {
        let thinkEndID: Int32 = 151_668
        var router = StreamedMoEEventRouter(
            thinkingConfig: .thinkTags(startsInside: true, toggleable: true),
            thinkingEnabled: true,
            thoughtCloseID: thinkEndID)
        var thinking = ""
        var content = ""
        var reclassified = false

        func collect(_ event: EngineEvent) {
            switch event {
            case .thinkingDelta(let delta): thinking += delta
            case .delta(let delta): content += delta
            case .thinkingReclassified: reclassified = true
            case .prefill: break
            case .completed: break
            }
        }

        router.consume(tokenID: 1, delta: "Compare the options.", emit: collect)
        router.consume(tokenID: thinkEndID, delta: "", emit: collect)
        router.consume(tokenID: 2, delta: "The answer is 42.", emit: collect)
        router.finish(emit: collect)

        #expect(thinking == "Compare the options.")
        #expect(content == "The answer is 42.")
        #expect(!reclassified)
    }

    @Test func flintEventRouterSplitsThoughtFromAnswerForTokenIDsAndChunkSplits() {
        let thinkStartID: Int32 = 150_006
        let thinkEndID: Int32 = 150_007
        let config = ThinkingConfig.thinkTags(startsInside: false, toggleable: false)

        // 1. Stripped token IDs (empty delta on both <think> and </think>)
        do {
            var router = StreamedMoEEventRouter(
                thinkingConfig: config,
                thinkingEnabled: true,
                thoughtOpenID: thinkStartID,
                thoughtCloseID: thinkEndID,
                preopened: false)
            var thinking = ""
            var content = ""
            var reclassified = false
            func collect(_ event: EngineEvent) {
                switch event {
                case .thinkingDelta(let d): thinking += d
                case .delta(let d): content += d
                case .thinkingReclassified: reclassified = true
                case .prefill: break
                case .completed: break
                }
            }
            router.consume(tokenID: thinkStartID, delta: "", emit: collect)
            router.consume(tokenID: 10, delta: "Draft the steps.", emit: collect)
            router.consume(tokenID: thinkEndID, delta: "", emit: collect)
            router.consume(tokenID: 11, delta: "Final answer.", emit: collect)
            router.finish(emit: collect)

            #expect(thinking == "Draft the steps.")
            #expect(content == "Final answer.")
            #expect(!reclassified)
        }

        // 2. Non-stripped ordinary tokens (delta carries <think> and </think>)
        do {
            var router = StreamedMoEEventRouter(
                thinkingConfig: config,
                thinkingEnabled: true,
                thoughtOpenID: thinkStartID,
                thoughtCloseID: thinkEndID,
                preopened: false)
            var thinking = ""
            var content = ""
            var reclassified = false
            func collect(_ event: EngineEvent) {
                switch event {
                case .thinkingDelta(let d): thinking += d
                case .delta(let d): content += d
                case .thinkingReclassified: reclassified = true
                case .prefill: break
                case .completed: break
                }
            }
            router.consume(tokenID: thinkStartID, delta: "<think>", emit: collect)
            router.consume(tokenID: 10, delta: "Reason first.", emit: collect)
            router.consume(tokenID: thinkEndID, delta: "</think>", emit: collect)
            router.consume(tokenID: 11, delta: "\nVisible reply.", emit: collect)
            router.finish(emit: collect)

            #expect(thinking == "Reason first.")
            #expect(content == "\nVisible reply.")
            #expect(!reclassified)
        }

        // 3. <think> and </think> split at every possible chunk offset
        let openTag = "<think>"
        let closeTag = "</think>"
        let thoughtBody = "Check edge cases."
        let answerBody = "Done."
        for openSplit in 1..<openTag.count {
            for closeSplit in 1..<closeTag.count {
                for preopened in [false, true] {
                    var router = StreamedMoEEventRouter(
                        thinkingConfig: config,
                        thinkingEnabled: true,
                        thoughtOpenID: thinkStartID,
                        thoughtCloseID: thinkEndID,
                        preopened: preopened)
                    var thinking = ""
                    var content = ""
                    var reclassified = false
                    func collect(_ event: EngineEvent) {
                        switch event {
                        case .thinkingDelta(let d): thinking += d
                        case .delta(let d): content += d
                        case .thinkingReclassified: reclassified = true
                        case .prefill: break
                        case .completed: break
                        }
                    }
                    let openIdx = openTag.index(openTag.startIndex, offsetBy: openSplit)
                    let closeIdx = closeTag.index(closeTag.startIndex, offsetBy: closeSplit)
                    router.consume(tokenID: 1, delta: String(openTag[..<openIdx]), emit: collect)
                    router.consume(tokenID: 2, delta: String(openTag[openIdx...]), emit: collect)
                    router.consume(tokenID: 3, delta: thoughtBody, emit: collect)
                    router.consume(tokenID: 4, delta: String(closeTag[..<closeIdx]), emit: collect)
                    router.consume(tokenID: 5, delta: String(closeTag[closeIdx...]) + "\n" + answerBody, emit: collect)
                    router.finish(emit: collect)

                    #expect(thinking == thoughtBody)
                    #expect(content == answerBody)
                    #expect(!reclassified)
                }
            }
        }

        // 4. Preopened Flint stream where model omits <think> and closes with </think>
        do {
            var router = StreamedMoEEventRouter(
                thinkingConfig: config,
                thinkingEnabled: true,
                thoughtOpenID: thinkStartID,
                thoughtCloseID: thinkEndID,
                preopened: true)
            var thinking = ""
            var content = ""
            var reclassified = false
            func collect(_ event: EngineEvent) {
                switch event {
                case .thinkingDelta(let d): thinking += d
                case .delta(let d): content += d
                case .thinkingReclassified: reclassified = true
                case .prefill: break
                case .completed: break
                }
            }
            router.consume(tokenID: 10, delta: "The user is asking how many r's are in Strawberry.", emit: collect)
            router.consume(tokenID: thinkEndID, delta: "", emit: collect)
            router.consume(tokenID: 11, delta: "There are 3 r's in Strawberry.", emit: collect)
            router.finish(emit: collect)

            #expect(thinking == "The user is asking how many r's are in Strawberry.")
            #expect(content == "There are 3 r's in Strawberry.")
            #expect(!content.contains("</think>"))
            #expect(!reclassified)
        }

        // 5. Preopened Flint stream where model emits <think> token ID and </think> token ID
        do {
            var router = StreamedMoEEventRouter(
                thinkingConfig: config,
                thinkingEnabled: true,
                thoughtOpenID: thinkStartID,
                thoughtCloseID: thinkEndID,
                preopened: true)
            var thinking = ""
            var content = ""
            var reclassified = false
            func collect(_ event: EngineEvent) {
                switch event {
                case .thinkingDelta(let d): thinking += d
                case .delta(let d): content += d
                case .thinkingReclassified: reclassified = true
                case .prefill: break
                case .completed: break
                }
            }
            router.consume(tokenID: thinkStartID, delta: "", emit: collect)
            router.consume(tokenID: 10, delta: "Count each r carefully.", emit: collect)
            router.consume(tokenID: thinkEndID, delta: "", emit: collect)
            router.consume(tokenID: 11, delta: "There are 3 r's.", emit: collect)
            router.finish(emit: collect)

            #expect(thinking == "Count each r carefully.")
            #expect(content == "There are 3 r's.")
            #expect(!reclassified)
        }

        // 6. Preopened Flint stream where model never emits </think> reclassifies as content
        do {
            var router = StreamedMoEEventRouter(
                thinkingConfig: config,
                thinkingEnabled: true,
                thoughtOpenID: thinkStartID,
                thoughtCloseID: thinkEndID,
                preopened: true)
            var content = ""
            var reclassified = false
            func collect(_ event: EngineEvent) {
                switch event {
                case .thinkingDelta: break
                case .delta(let d): content += d
                case .thinkingReclassified: reclassified = true
                case .prefill: break
                case .completed: break
                }
            }
            router.consume(tokenID: 10, delta: "Direct reply with no closing think tag.", emit: collect)
            router.finish(emit: collect)

            #expect(content == "Direct reply with no closing think tag.")
            #expect(reclassified)
        }
    }

    @MainActor
    @Test func showThinkingToastSetsToastAndStyle() {
        let controller = ChatController()
        controller.showThinkingToast("Thinking is always on for SSD · Flint 40B A2.5B", enabled: true)
        #expect(controller.effectiveSwitchToast == "Thinking is always on for SSD · Flint 40B A2.5B")
        #expect(controller.switchToastStyle == .thinking(enabled: true))

        controller.showThinkingToast("Thinking off", enabled: false)
        #expect(controller.effectiveSwitchToast == "Thinking off")
        #expect(controller.switchToastStyle == .thinking(enabled: false))
    }

    @Test func perModelPresetsIsolationAndSlowNotices() throws {
        let gib: UInt64 = 1_073_741_824
        let gemma = StreamedMoEInstall.standard
        let qwen36 = StreamedMoEInstall.qwen36
        let ornith = StreamedMoEInstall.ornith15
        let lfm25 = StreamedMoEInstall.lfm25
        let flint = StreamedMoEInstall.flint

        // Architecture-aware RAM presets.
        #expect(gemma.recommendedExpertCacheSlots(physicalMemoryBytes: 8 * gib) == 8)
        #expect(gemma.recommendedExpertCacheSlots(physicalMemoryBytes: 16 * gib) == 16)
        #expect(gemma.recommendedExpertCacheSlots(physicalMemoryBytes: 24 * gib) == 32)
        #expect(gemma.recommendedExpertCacheSlots(physicalMemoryBytes: 32 * gib) == 32)

        for variant in [qwen36, ornith] {
            #expect(variant.recommendedExpertCacheSlots(physicalMemoryBytes: 8 * gib) == 16)
            #expect(variant.recommendedExpertCacheSlots(physicalMemoryBytes: 16 * gib) == 24)
            #expect(variant.recommendedExpertCacheSlots(physicalMemoryBytes: 24 * gib) == 32)
            #expect(variant.recommendedExpertCacheSlots(physicalMemoryBytes: 32 * gib) == 32)
        }

        #expect(lfm25.recommendedExpertCacheSlots(physicalMemoryBytes: 8 * gib) == 8)
        #expect(lfm25.recommendedExpertCacheSlots(physicalMemoryBytes: 16 * gib) == 16)
        #expect(lfm25.recommendedExpertCacheSlots(physicalMemoryBytes: 24 * gib) == 16)
        #expect(lfm25.recommendedExpertCacheSlots(physicalMemoryBytes: 32 * gib) == 24)

        #expect(flint.recommendedExpertCacheSlots(physicalMemoryBytes: 8 * gib) == 16)
        #expect(flint.recommendedExpertCacheSlots(physicalMemoryBytes: 16 * gib) == 24)
        #expect(flint.recommendedExpertCacheSlots(physicalMemoryBytes: 24 * gib) == 32)
        #expect(flint.recommendedExpertCacheSlots(physicalMemoryBytes: 32 * gib) == 32)

        #expect(gemma.recommendedContextTokens(physicalMemoryBytes: 16 * gib) == 4_096)
        #expect(gemma.recommendedContextTokens(physicalMemoryBytes: 24 * gib) == 8_192)
        #expect(lfm25.recommendedContextTokens(physicalMemoryBytes: 32 * gib) == 8_192)

        let suiteName = "MLXChatTests.StreamedMoEPerModel.\(UUID().uuidString)"
        let defaults = try #require(UserDefaults(suiteName: suiteName))
        defer { defaults.removePersistentDomain(forName: suiteName) }

        // Per-model defaults and isolation between lfm25 and qwen36.
        let initialLFM = StreamedMoERuntimeSettings.current(
            for: lfm25, defaults: defaults, physicalMemoryBytes: 24 * gib)
        #expect(initialLFM.contextTokens == 8_192)
        #expect(initialLFM.expertCacheSlots == 16)

        let initialQwen = StreamedMoERuntimeSettings.current(
            for: qwen36, defaults: defaults, physicalMemoryBytes: 24 * gib)
        #expect(initialQwen.contextTokens == 8_192)
        #expect(initialQwen.expertCacheSlots == 32)

        StreamedMoERuntimeSettings.setExpertCacheSlots(8, for: lfm25, defaults: defaults)
        StreamedMoERuntimeSettings.setContextTokens(16_384, for: lfm25.modelID, defaults: defaults)

        let updatedLFM = StreamedMoERuntimeSettings.current(
            for: lfm25, defaults: defaults, physicalMemoryBytes: 24 * gib)
        #expect(updatedLFM.contextTokens == 16_384)
        #expect(updatedLFM.expertCacheSlots == 8)

        let isolatedQwen = StreamedMoERuntimeSettings.current(
            for: qwen36, defaults: defaults, physicalMemoryBytes: 24 * gib)
        #expect(isolatedQwen.contextTokens == 8_192)
        #expect(isolatedQwen.expertCacheSlots == 32)

        // applyRecommendedSettingsIfUnconfigured seeds once and never overwrites user overrides.
        #expect(!StreamedMoERuntimeSettings.hasConfiguredSettings(for: flint, defaults: defaults))
        StreamedMoERuntimeSettings.applyRecommendedSettingsIfUnconfigured(
            for: flint, defaults: defaults, physicalMemoryBytes: 24 * gib)
        #expect(StreamedMoERuntimeSettings.hasConfiguredSettings(for: flint, defaults: defaults))
        let seededFlint = StreamedMoERuntimeSettings.current(
            for: flint, defaults: defaults, physicalMemoryBytes: 24 * gib)
        #expect(seededFlint.contextTokens == 8_192)
        #expect(seededFlint.expertCacheSlots == 32)

        StreamedMoERuntimeSettings.setExpertCacheSlots(16, for: flint, defaults: defaults)
        StreamedMoERuntimeSettings.setContextTokens(4_096, for: flint.modelID, defaults: defaults)
        StreamedMoERuntimeSettings.applyRecommendedSettingsIfUnconfigured(
            for: flint, defaults: defaults, physicalMemoryBytes: 24 * gib)
        let customFlint = StreamedMoERuntimeSettings.current(
            for: flint, defaults: defaults, physicalMemoryBytes: 24 * gib)
        #expect(customFlint.contextTokens == 4_096)
        #expect(customFlint.expertCacheSlots == 16)

        // Slow-performance notices appear strictly below each model's recommended slots.
        let qwenNotice = try #require(
            qwen36.slowPerformanceNotice(forSlots: 16, physicalMemoryBytes: 24 * gib))
        #expect(qwenNotice.contains("32-slot"))
        #expect(qwenNotice.contains(qwen36.displayName))
        #expect(qwen36.slowPerformanceNotice(forSlots: 32, physicalMemoryBytes: 24 * gib) == nil)

        let lfmNotice = try #require(
            lfm25.slowPerformanceNotice(forSlots: 16, physicalMemoryBytes: 32 * gib))
        #expect(lfmNotice.contains("24-slot"))
        #expect(lfmNotice.contains(lfm25.displayName))
        #expect(lfm25.slowPerformanceNotice(forSlots: 24, physicalMemoryBytes: 32 * gib) == nil)
        #expect(lfm25.slowPerformanceNotice(forSlots: 32, physicalMemoryBytes: 32 * gib) == nil)

        let gemmaNotice = try #require(
            gemma.slowPerformanceNotice(forSlots: 8, physicalMemoryBytes: 16 * gib))
        #expect(gemmaNotice.contains("16-slot"))
        #expect(gemma.slowPerformanceNotice(forSlots: 16, physicalMemoryBytes: 16 * gib) == nil)

        let flintNotice = try #require(
            flint.slowPerformanceNotice(forSlots: 24, physicalMemoryBytes: 24 * gib))
        #expect(flintNotice.contains("32-slot"))
        #expect(flint.slowPerformanceNotice(forSlots: 32, physicalMemoryBytes: 24 * gib) == nil)
    }
}
