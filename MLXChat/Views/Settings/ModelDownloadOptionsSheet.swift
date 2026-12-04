import SwiftUI

enum ModelDownloadMode: String, Hashable {
    case mlx
    case ssdStreamed

    static let defaultMode: ModelDownloadMode = .mlx

    static func availableModes(for modelID: String) -> [ModelDownloadMode] {
        let streams = StreamedMoEInstall.supportsSSDStreaming(sourceModelID: modelID)
            || MLXStreamedInstall.supportsSSDStreaming(sourceModelID: modelID)
        let mlxBlocked = ModelCatalog.model(for: modelID)?.installRestriction != nil
        if streams && mlxBlocked { return [.ssdStreamed] }
        return streams ? [.mlx, .ssdStreamed] : [.mlx]
    }
}

/// One download flow for all catalog models. MLX is always selected first;
/// the SSD option only appears for the exact MoE checkpoint TurboFieldfare supports.
struct ModelDownloadOptionsSheet: View {
    @Environment(ChatController.self) private var chat
    @Environment(\.dismiss) private var dismiss

    let model: CatalogModel
    @State private var selectedMode: ModelDownloadMode
    @State private var registrationError: String?
    @State private var selectedContextTokens: Int
    @State private var selectedExpertCacheSlots: Int

    init(model: CatalogModel, initialMode: ModelDownloadMode = .defaultMode) {
        self.model = model
        let allowed = ModelDownloadMode.availableModes(for: model.id)
        let resolvedMode = allowed.contains(initialMode)
            ? initialMode
            : (allowed.first ?? .defaultMode)
        _selectedMode = State(initialValue: resolvedMode)

        if let mlxVariant = MLXStreamedInstall.variant(forSourceModelID: model.id) {
            _selectedContextTokens = State(
                initialValue: MLXStreamedInstall.currentContextTokens(for: mlxVariant))
            _selectedExpertCacheSlots = State(
                initialValue: MLXStreamedInstall.currentExpertCacheSlots(for: mlxVariant))
        } else if let streamedVariant = StreamedMoEInstall.variant(forSourceModelID: model.id) {
            let settings = StreamedMoERuntimeSettings.current(for: streamedVariant)
            _selectedContextTokens = State(initialValue: settings.contextTokens)
            _selectedExpertCacheSlots = State(initialValue: settings.expertCacheSlots)
        } else {
            let settings = StreamedMoERuntimeSettings.current()
            _selectedContextTokens = State(initialValue: settings.contextTokens)
            _selectedExpertCacheSlots = State(initialValue: settings.expertCacheSlots)
        }
    }

    private var store: ModelStore { chat.modelStore }
    private var streamedVariant: StreamedMoEVariant? {
        StreamedMoEInstall.variant(forSourceModelID: model.id)
    }
    private var mlxStreamedVariant: MLXStreamedVariant? {
        MLXStreamedInstall.variant(forSourceModelID: model.id)
    }
    private var supportsSSDStreaming: Bool { streamedVariant != nil || mlxStreamedVariant != nil }
    private var streamedModelID: String? { streamedVariant?.modelID ?? mlxStreamedVariant?.modelID }
    private var recommendedExpertCacheSlots: Int? {
        mlxStreamedVariant?.recommendedExpertCacheSlots()
            ?? streamedVariant?.recommendedExpertCacheSlots()
    }
    private var effectiveExpertCacheSlots: Int {
        if let mlxStreamedVariant {
            return mlxStreamedVariant.clampedExpertCacheSlots(selectedExpertCacheSlots)
        }
        return selectedExpertCacheSlots
    }
    private var slowPerformanceNotice: String? {
        if let mlxStreamedVariant {
            return mlxStreamedVariant.slowPerformanceNotice(forSlots: effectiveExpertCacheSlots)
        }
        return streamedVariant?.slowPerformanceNotice(forSlots: selectedExpertCacheSlots)
    }
    private var hasSharedWeightsOnDisk: Bool {
        mlxStreamedVariant.map { store.hasUnderlyingMLXWeights(for: $0.sourceModelID) } ?? false
    }
    private var isSSDReady: Bool {
        streamedModelID.map(store.isAvailable) ?? false
    }
    private var isSSDDownloading: Bool {
        streamedModelID.map(store.isDownloading) ?? false
    }
    private var managedSSDInstallState: StreamedManagedInstallState {
        streamedModelID.map(store.managedStreamedInstallState) ?? .none
    }

    private var sheetTitle: String {
        store.isAvailable(model.id)
            || isSSDReady
            || managedSSDInstallState == .complete
            || hasSharedWeightsOnDisk
            ? "Use \(model.displayName)"
            : "Download \(model.displayName)"
    }

    private var gemmaVisionPackStatus: (missing: Bool, isManaged: Bool) {
        streamedModelID.map(store.gemmaVisionPackMissing) ?? (false, false)
    }

    private var gemmaVisionCompanionMissing: Bool {
        gemmaVisionPackStatus.missing && gemmaVisionPackStatus.isManaged
    }

    private var externalGemmaVisionCompanionMissing: Bool {
        gemmaVisionPackStatus.missing && !gemmaVisionPackStatus.isManaged
    }

    private var streamedStatusTitle: String {
        if gemmaVisionCompanionMissing { return "Vision pack needed" }
        if externalGemmaVisionCompanionMissing { return "Vision pack not found" }
        if isSSDReady { return "Ready to use" }
        if mlxStreamedVariant != nil {
            return hasSharedWeightsOnDisk ? "Shared weights ready" : "Automatic setup"
        }
        switch managedSSDInstallState {
        case .complete: return "Install found"
        case .resumable: return "Saved download"
        case .none: return "Automatic setup"
        }
    }

    private var streamedStatusIcon: String {
        if gemmaVisionCompanionMissing || externalGemmaVisionCompanionMissing {
            return "exclamationmark.triangle.fill"
        }
        if isSSDReady { return "checkmark.circle.fill" }
        if mlxStreamedVariant != nil {
            return hasSharedWeightsOnDisk ? "externaldrive.fill" : "sparkles"
        }
        switch managedSSDInstallState {
        case .complete: return "externaldrive.fill"
        case .resumable: return "arrow.clockwise.circle.fill"
        case .none: return "sparkles"
        }
    }

    private var streamedStatusColor: Color {
        if gemmaVisionCompanionMissing || externalGemmaVisionCompanionMissing {
            return Color.iconOrange
        }
        if isSSDReady { return Color.brandGreen }
        return .primary
    }

    private var ssdPrimaryActionTitle: String {
        if gemmaVisionCompanionMissing {
            return "Download vision pack"
        }
        if mlxStreamedVariant != nil {
            if isSSDReady { return "Use SSD Model" }
            return hasSharedWeightsOnDisk ? "Enable SSD Model" : "Download SSD Model"
        }
        if isSSDReady || managedSSDInstallState == .complete {
            return "Use SSD Model"
        }
        return managedSSDInstallState == .resumable
            ? "Resume SSD Download" : "Download SSD Model"
    }

    var body: some View {
        VStack(spacing: 0) {
            Text(sheetTitle)
                .font(Studio.sans(13, weight: .semibold))
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(14)

            Divider()

            ScrollView {
                VStack(spacing: 14) {
                    hero
                    modeChoices
                    if selectedMode == .ssdStreamed {
                        streamedRuntimeControls
                        streamedStatus
                    }
                }
                .padding(18)
            }

            Divider()
            footer
        }
        .frame(width: 540, height: supportsSSDStreaming ? 740 : 470)
        .onAppear {
            loadPerModelRuntimeSettings()
            store.refreshStorageStats()
        }
        .onChange(of: isSSDReady) { wasReady, isReady in
            ssdReadinessChanged(wasReady: wasReady, isReady: isReady)
        }
        .alert(
            "Couldn’t use model",
            isPresented: Binding(
                get: { registrationError != nil },
                set: { if !$0 { registrationError = nil } })
        ) {
            Button("OK", role: .cancel) { registrationError = nil }
        } message: {
            Text(registrationError ?? "Unknown error")
        }
    }

    private var streamedRuntimeControls: some View {
        VStack(alignment: .leading, spacing: 14) {
            Label("Runtime balance", systemImage: "memorychip")
                .font(Studio.body14Semibold)

            if mlxStreamedVariant?.supportsFixedContextCap == false {
                VStack(alignment: .leading, spacing: 5) {
                    Text("Context")
                        .font(Studio.body13)
                    Text("Grows on demand (30/40 layers are fixed-size DeltaNet; TurboQuant compresses the 10 attention layers after 512 tokens when enabled).")
                        .font(Studio.sans(10))
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                        .accessibilityIdentifier("ssdContextDynamicNote")
                }
            } else {
                VStack(alignment: .leading, spacing: 7) {
                    HStack {
                        Text("Context")
                            .font(Studio.body13)
                        Spacer()
                        Text("Larger values use more RAM for the FP16 KV cache.")
                            .font(Studio.sans(10))
                            .foregroundStyle(.secondary)
                    }
                    let contextSelection = Binding<Int>(
                        get: { selectedContextTokens },
                        set: { updateContextTokens($0) })
                    Picker("Context", selection: contextSelection) {
                        ForEach(StreamedMoERuntimeSettings.allowedContextTokens, id: \.self) { tokens in
                            Text("\(tokens / 1_024)K").tag(tokens)
                        }
                    }
                    .pickerStyle(.segmented)
                    .labelsHidden()
                    .disabled(chat.isStreaming)
                    .accessibilityIdentifier("ssdContextPicker")
                }
            }

            VStack(alignment: .leading, spacing: 7) {
                HStack(spacing: 6) {
                    Text("Expert cache")
                        .font(Studio.body13)
                    Spacer()
                    if let recommendedSlots = recommendedExpertCacheSlots {
                        Text("Recommended: \(recommendedSlots)")
                            .font(Studio.sans(10))
                            .foregroundStyle(.secondary)
                        if effectiveExpertCacheSlots != recommendedSlots {
                            Button("Reset") {
                                resetToRecommendedSettings()
                            }
                            .buttonStyle(.borderless)
                            .font(Studio.sans(10, weight: .semibold))
                            .foregroundStyle(Color.iconBlue)
                            .disabled(chat.isStreaming)
                            .accessibilityIdentifier("ssdExpertCacheReset")
                        }
                    } else {
                        Text("More slots reduce SSD reads and keep more experts in RAM.")
                            .font(Studio.sans(10))
                            .foregroundStyle(.secondary)
                    }
                }
                if let mlxStreamedVariant {
                    let effectiveSlots = effectiveExpertCacheSlots
                    let slotsBytes = mlxStreamedVariant.expertCacheBytes(forSlots: effectiveSlots)
                    let slotSelection = Binding<Int>(
                        get: { effectiveExpertCacheSlots },
                        set: { updateExpertCacheSlots($0) })
                    Picker("Expert cache", selection: slotSelection) {
                        ForEach(mlxStreamedVariant.allowedExpertCacheSlots, id: \.self) { slots in
                            Text("\(slots)").tag(slots)
                        }
                    }
                    .pickerStyle(.segmented)
                    .labelsHidden()
                    .disabled(chat.isStreaming)
                    .accessibilityIdentifier("ssdExpertCachePicker")
                    if effectiveSlots >= mlxStreamedVariant.expertCount {
                        if mlxStreamedVariant.expertCount >= 256, mlxStreamedVariant.lazyVisionBytes > 0 {
                            Text("All \(mlxStreamedVariant.expertCount) experts stay in RAM (~\(Self.storage(slotsBytes)) + ~\(Self.storage(mlxStreamedVariant.residentCoreBytes)) core; ~\(Self.storage(mlxStreamedVariant.lazyVisionBytes)) vision loads only when you attach an image) while the n-gram table streams from SSD — fastest mode.")
                                .font(Studio.sans(10))
                                .foregroundStyle(.secondary)
                                .fixedSize(horizontal: false, vertical: true)
                                .accessibilityIdentifier("ssdExpertCacheMemory")
                        } else if mlxStreamedVariant.expertCount >= 256 {
                            Text("All \(mlxStreamedVariant.expertCount) experts stay in RAM (~\(Self.storage(slotsBytes))) while the n-gram table streams from SSD — fastest mode.")
                                .font(Studio.sans(10))
                                .foregroundStyle(.secondary)
                                .fixedSize(horizontal: false, vertical: true)
                                .accessibilityIdentifier("ssdExpertCacheMemory")
                        } else {
                            Text("All \(mlxStreamedVariant.expertCount) experts stay cached in RAM (about \(Self.storage(slotsBytes))) — fastest mode, zero SSD reads after warmup.")
                                .font(Studio.sans(10))
                                .foregroundStyle(.secondary)
                                .fixedSize(horizontal: false, vertical: true)
                                .accessibilityIdentifier("ssdExpertCacheMemory")
                        }
                    } else if mlxStreamedVariant.lazyVisionBytes > 0 {
                        Text("\(effectiveSlots) slots use about \(Self.storage(slotsBytes)) for experts (+ ~\(Self.storage(mlxStreamedVariant.residentCoreBytes)) core; ~\(Self.storage(mlxStreamedVariant.lazyVisionBytes)) vision loads only when you attach an image).")
                            .font(Studio.sans(10))
                            .foregroundStyle(.secondary)
                            .fixedSize(horizontal: false, vertical: true)
                            .accessibilityIdentifier("ssdExpertCacheMemory")
                    } else {
                        Text("\(effectiveSlots) slots use about \(Self.storage(slotsBytes)) of RAM for \(mlxStreamedVariant.displayName) once filled.")
                            .font(Studio.sans(10))
                            .foregroundStyle(.secondary)
                            .fixedSize(horizontal: false, vertical: true)
                            .accessibilityIdentifier("ssdExpertCacheMemory")
                    }
                } else {
                    let slotSelection = Binding<Int>(
                        get: { selectedExpertCacheSlots },
                        set: { updateExpertCacheSlots($0) })
                    Picker("Expert cache", selection: slotSelection) {
                        ForEach(StreamedMoERuntimeSettings.allowedExpertCacheSlots, id: \.self) { slots in
                            Text("\(slots)").tag(slots)
                        }
                    }
                    .pickerStyle(.segmented)
                    .labelsHidden()
                    .disabled(chat.isStreaming)
                    .accessibilityIdentifier("ssdExpertCachePicker")
                    if let streamedVariant {
                        Text("\(selectedExpertCacheSlots) slots use about \(Self.storage(UInt64(selectedExpertCacheSlots) * streamedVariant.architecture.expertCacheBytesPerSlot)) of RAM for \(streamedVariant.displayName) once filled.")
                            .font(Studio.sans(10))
                            .foregroundStyle(.secondary)
                            .fixedSize(horizontal: false, vertical: true)
                            .accessibilityIdentifier("ssdExpertCacheMemory")
                    }
                }

                if let slowNotice = slowPerformanceNotice {
                    HStack(alignment: .top, spacing: 5) {
                        Image(systemName: "exclamationmark.triangle")
                            .font(.system(size: 10, weight: .semibold))
                            .padding(.top, 1)
                        Text(slowNotice)
                            .font(Studio.sans(10))
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    .foregroundStyle(Color.iconOrange)
                    .accessibilityElement(children: .combine)
                    .accessibilityIdentifier("ssdExpertCacheSlowWarning")
                }
            }

            Text(mlxStreamedVariant?.supportsFixedContextCap == false
                ? "Changes reload only the SSD-streamed engine; standard MLX models are unchanged."
                : "The two controls are independent. Changes reload only the SSD-streamed engine; standard MLX models are unchanged.")
                .font(Studio.sans(10))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .studioCard(stroke: .iconBlue.opacity(0.45))
    }

    private var hero: some View {
        VStack(spacing: 8) {
            Image(systemName: selectedMode == .ssdStreamed
                ? "externaldrive.fill" : "shippingbox.fill")
                .font(.system(size: 21, weight: .semibold))
                .foregroundStyle(.white)
                .frame(width: 48, height: 48)
                .background(Circle().fill(selectedMode == .ssdStreamed
                    ? Color.iconBlue : Color.brandGreen))
            Text(model.displayName)
                .font(Studio.sans(21, weight: .bold))
            Text(heroSubtitle)
                .font(Studio.body13)
                .foregroundStyle(Color.subtitleGray)
                .multilineTextAlignment(.center)
                .frame(maxWidth: 430)
        }
        .padding(.bottom, 2)
    }

    private var heroSubtitle: String {
        guard supportsSSDStreaming else {
            return "This model uses the standard MLX download and runtime."
        }
        if model.installRestriction != nil {
            return "This MoE model runs from SSD. The shared core and KV cache stay in memory while routed experts stream from disk."
        }
        return "Choose how this MoE model runs. MLX is the default; SSD streaming is an optional low-memory layout."
    }

    private var modeChoices: some View {
        VStack(spacing: 10) {
            if model.installRestriction == nil {
                DownloadModeCard(
                    icon: "shippingbox.fill",
                    tint: .brandGreen,
                    title: "Standard MLX",
                    subtitle: "Loads the normal model files through MLX. Best default when memory is available.",
                    badges: ["Default", "MLX", model.quantLabel],
                    selected: selectedMode == .mlx,
                    accessibilityIdentifier: "downloadMode.mlx") {
                        selectedMode = .mlx
                    }
            }

            if supportsSSDStreaming {
                DownloadModeCard(
                    icon: "externaldrive.fill",
                    tint: .iconBlue,
                    title: "SSD-Streamed",
                    subtitle: "Keeps the shared core and KV cache in memory, then reads routed experts from SSD.",
                    badges: ["Opt in", "Low memory", "MoE only"],
                    selected: selectedMode == .ssdStreamed,
                    accessibilityIdentifier: "downloadMode.ssd") {
                        selectedMode = .ssdStreamed
                    }
            }
        }
    }

    @ViewBuilder
    private var streamedStatus: some View {
        if let streamedVariant {
            VStack(alignment: .leading, spacing: 10) {
            Label(streamedStatusTitle, systemImage: streamedStatusIcon)
                .font(Studio.body14Semibold)
                .foregroundStyle(streamedStatusColor)

            if let progress = store.streamedInstallProgress(
                for: streamedVariant.modelID), isSSDDownloading {
                Text(progress.title)
                    .font(Studio.body13)
                    .foregroundStyle(Color.subtitleGray)
                ProgressView(value: progress.fraction ?? 0.01)
                    .progressViewStyle(.linear)
                    .tint(Color.iconBlue)
                    .accessibilityIdentifier("ssdInstallProgress")
                if let downloaded = progress.downloadedBytes,
                   let total = progress.totalBytes {
                    Text("\(Self.storage(downloaded)) of \(Self.storage(total))")
                        .font(Studio.sans(10).monospacedDigit())
                        .foregroundStyle(.secondary)
                }
            } else if gemmaVisionCompanionMissing {
                Text("The SSD text model is ready. Download the vision pack to attach images. This fetches only the companion, not the text model again.")
                    .font(Studio.body13)
                    .foregroundStyle(Color.subtitleGray)
                    .fixedSize(horizontal: false, vertical: true)
                Text("Download: about \(Self.storage(StreamedMoEInstall.approximateVisionCompanionBytes)) · Free: \(Self.storage(UInt64(max(store.availableBytes, 0))))")
                    .font(Studio.sans(10))
                    .foregroundStyle(.secondary)
            } else if externalGemmaVisionCompanionMissing {
                Text("The external SSD text model is ready, but no sibling vision pack was found beside that folder. Add its companion vision directory next to it to attach images.")
                    .font(Studio.body13)
                    .foregroundStyle(Color.subtitleGray)
                    .fixedSize(horizontal: false, vertical: true)
            } else if isSSDReady {
                Text("MLX Chat validated the streamed layout. The install stays on disk and only the experts needed for each token enter memory.")
                    .font(Studio.body13)
                    .foregroundStyle(Color.subtitleGray)
                    .fixedSize(horizontal: false, vertical: true)
            } else if managedSSDInstallState == .complete {
                Text("MLX Chat found managed .gturbo files that are not active. Use the SSD model to validate and register them, or remove them from Manage Models.")
                    .font(Studio.body13)
                    .foregroundStyle(Color.subtitleGray)
                    .fixedSize(horizontal: false, vertical: true)
            } else if managedSSDInstallState == .resumable {
                Text("MLX Chat found a saved SSD download. Resume it to fetch only the remaining verified ranges, or remove it from Manage Models.")
                    .font(Studio.body13)
                    .foregroundStyle(Color.subtitleGray)
                    .fixedSize(horizontal: false, vertical: true)
            } else {
                Text("MLX Chat will download, repack, verify, register, and select the SSD model for you. No Terminal or setup command is needed. The download can resume after cancellation.")
                    .font(Studio.body13)
                    .foregroundStyle(Color.subtitleGray)
                    .fixedSize(horizontal: false, vertical: true)
                Text("Download: about \(Self.storage(streamedVariant.approximateDownloadBytes)) · Free: \(Self.storage(UInt64(max(store.availableBytes, 0))))")
                    .font(Studio.sans(10))
                    .foregroundStyle(.secondary)
            }

            if let error = store.streamedInstallError(
                for: streamedVariant.modelID) {
                Label(error, systemImage: "exclamationmark.triangle.fill")
                    .font(Studio.sans(10))
                    .foregroundStyle(Color.iconOrange)
                    .fixedSize(horizontal: false, vertical: true)
            }

            if !isSSDDownloading {
                Button("Use Existing .gturbo Folder…") { chooseInstall() }
                    .buttonStyle(.bordered)
                    .font(Studio.sans(10, weight: .semibold))
                    .accessibilityIdentifier("chooseExistingStreamedInstall")
            }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .studioCard(stroke: (gemmaVisionCompanionMissing || externalGemmaVisionCompanionMissing)
                ? .iconOrange.opacity(0.45)
                : (isSSDReady ? .brandGreen.opacity(0.45) : .cardStroke))
        } else if let mlxStreamedVariant {
            VStack(alignment: .leading, spacing: 10) {
                Label(streamedStatusTitle, systemImage: streamedStatusIcon)
                    .font(Studio.body14Semibold)
                    .foregroundStyle(streamedStatusColor)

                if let fraction = store.downloadProgress[mlxStreamedVariant.sourceModelID] {
                    Text("Downloading shared MLX weights…")
                        .font(Studio.body13)
                        .foregroundStyle(Color.subtitleGray)
                    ProgressView(value: max(0.01, fraction))
                        .progressViewStyle(.linear)
                        .tint(Color.iconBlue)
                        .accessibilityIdentifier("ssdInstallProgress")
                } else if isSSDReady {
                    Text("SSD-streamed mode is active on the shared MLX download. Only the shared core, KV cache, and active expert cache stay in memory while routed experts stream from SSD.")
                        .font(Studio.body13)
                        .foregroundStyle(Color.subtitleGray)
                        .fixedSize(horizontal: false, vertical: true)
                } else if hasSharedWeightsOnDisk {
                    Text("The MLX weights are already on disk. Enabling SSD-streamed mode reuses the same download with no extra copy or repack.")
                        .font(Studio.body13)
                        .foregroundStyle(Color.subtitleGray)
                        .fixedSize(horizontal: false, vertical: true)
                } else {
                    Text("MLX Chat downloads the MLX checkpoint once and streams routed experts from SSD with no extra copy or repack.")
                        .font(Studio.body13)
                        .foregroundStyle(Color.subtitleGray)
                        .fixedSize(horizontal: false, vertical: true)
                    Text("Download: about \(Self.storage(mlxStreamedVariant.approximateDownloadBytes)) · Free: \(Self.storage(UInt64(max(store.availableBytes, 0))))")
                        .font(Studio.sans(10))
                        .foregroundStyle(.secondary)
                }

                if let error = store.downloadError(for: mlxStreamedVariant.modelID) {
                    Label(error, systemImage: "exclamationmark.triangle.fill")
                        .font(Studio.sans(10))
                        .foregroundStyle(Color.iconOrange)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .studioCard(stroke: isSSDReady ? .brandGreen.opacity(0.45) : .cardStroke)
        }
    }

    private var footer: some View {
        HStack {
            Button(isSSDDownloading ? "Close" : "Cancel") { dismiss() }
                .keyboardShortcut(.cancelAction)
            Spacer()
            if selectedMode == .mlx {
                Button((store.isAvailable(model.id) || hasSharedWeightsOnDisk)
                    ? "Use MLX Model" : "Download MLX Model") {
                    useOrDownloadMLX()
                }
                .keyboardShortcut(.defaultAction)
                .buttonStyle(.borderedProminent)
                .tint(Color.brandGreen)
                .accessibilityIdentifier("confirmModelDownload")
            } else if isSSDDownloading {
                Button("Cancel Download", role: .destructive) {
                    if let streamedModelID {
                        store.cancelDownload(streamedModelID)
                    }
                }
                .accessibilityIdentifier("cancelSSDDownload")
            } else {
                Button(ssdPrimaryActionTitle) {
                    useOrDownloadSSD()
                }
                .keyboardShortcut(.defaultAction)
                .buttonStyle(.borderedProminent)
                .tint(Color.iconBlue)
                .accessibilityIdentifier("confirmModelDownload")
            }
        }
        .padding(14)
    }

    private func chooseInstall() {
        guard let streamedVariant, let streamedModelID else { return }
        guard let directory = StreamedModelPicker.pickDirectory(
            for: streamedVariant) else { return }
        registrationError = store.registerStreamedModelDirectory(
            modelID: streamedModelID,
            directory: directory)
        if registrationError == nil {
            StreamedMoERuntimeSettings.applyRecommendedSettingsIfUnconfigured(for: streamedVariant)
            chat.selectModel(streamedModelID)
            dismiss()
        }
    }

    private func useOrDownloadMLX() {
        if store.isAvailable(model.id) {
            chat.selectModel(model.id)
        } else if hasSharedWeightsOnDisk {
            store.enableMLXSourceModel(model.id)
            chat.selectModel(model.id)
        } else {
            store.download(model.id)
        }
        dismiss()
    }

    private func useOrDownloadSSD() {
        guard let streamedModelID else { return }
        if let mlxStreamedVariant {
            MLXStreamedInstall.applyRecommendedSettingsIfUnconfigured(for: mlxStreamedVariant)
            let wasSelected = chat.selectedModelID == streamedModelID
            if store.hasUnderlyingMLXWeights(for: mlxStreamedVariant.sourceModelID) {
                store.enableMLXStreamedModel(mlxStreamedVariant.modelID)
                chat.selectModel(mlxStreamedVariant.modelID)
                if wasSelected {
                    chat.preloadSelectedModelIfAvailable()
                }
            } else {
                store.enableAndDownloadMLXStreamedModel(mlxStreamedVariant.modelID)
            }
            dismiss()
            return
        }
        if let streamedVariant {
            StreamedMoERuntimeSettings.applyRecommendedSettingsIfUnconfigured(for: streamedVariant)
        }
        if gemmaVisionCompanionMissing {
            store.installStreamedModel(streamedModelID)
            return
        }
        if isSSDReady {
            let wasSelected = chat.selectedModelID == streamedModelID
            chat.selectModel(streamedModelID)
            if wasSelected {
                chat.preloadSelectedModelIfAvailable()
            }
            dismiss()
        } else {
            store.installStreamedModel(streamedModelID)
        }
    }

    private func ssdReadinessChanged(wasReady: Bool, isReady: Bool) {
        guard selectedMode == .ssdStreamed, !wasReady, isReady else { return }
        guard let streamedModelID else { return }
        chat.selectModel(streamedModelID)
        dismiss()
    }

    private func loadPerModelRuntimeSettings() {
        if let mlxStreamedVariant {
            MLXStreamedInstall.applyRecommendedSettingsIfUnconfigured(for: mlxStreamedVariant)
            selectedContextTokens = MLXStreamedInstall.currentContextTokens(for: mlxStreamedVariant)
            selectedExpertCacheSlots = MLXStreamedInstall.currentExpertCacheSlots(
                for: mlxStreamedVariant)
        } else if let streamedVariant {
            StreamedMoERuntimeSettings.applyRecommendedSettingsIfUnconfigured(for: streamedVariant)
            let settings = StreamedMoERuntimeSettings.current(for: streamedVariant)
            selectedContextTokens = settings.contextTokens
            selectedExpertCacheSlots = settings.expertCacheSlots
        }
    }

    private func updateContextTokens(_ tokens: Int) {
        guard tokens != selectedContextTokens else { return }
        selectedContextTokens = tokens
        if let mlxStreamedVariant {
            MLXStreamedInstall.setContextTokens(tokens, for: mlxStreamedVariant)
        } else if let streamedVariant {
            StreamedMoERuntimeSettings.setContextTokens(tokens, for: streamedVariant.modelID)
        }
        chat.runtime.streamedModelSettingsDidChange(for: streamedModelID)
    }

    private func updateExpertCacheSlots(_ slots: Int) {
        if let mlxStreamedVariant {
            let clamped = mlxStreamedVariant.clampedExpertCacheSlots(slots)
            guard clamped != selectedExpertCacheSlots else { return }
            selectedExpertCacheSlots = clamped
            MLXStreamedInstall.setExpertCacheSlots(clamped, for: mlxStreamedVariant)
        } else if let streamedVariant {
            guard slots != selectedExpertCacheSlots else { return }
            selectedExpertCacheSlots = slots
            StreamedMoERuntimeSettings.setExpertCacheSlots(slots, for: streamedVariant)
        } else {
            return
        }
        chat.runtime.streamedModelSettingsDidChange(for: streamedModelID)
    }

    private func resetToRecommendedSettings() {
        var changed = false
        if let mlxStreamedVariant {
            let recommendedSlots = mlxStreamedVariant.recommendedExpertCacheSlots()
            if selectedExpertCacheSlots != recommendedSlots {
                selectedExpertCacheSlots = recommendedSlots
                MLXStreamedInstall.setExpertCacheSlots(recommendedSlots, for: mlxStreamedVariant)
                changed = true
            }
            if mlxStreamedVariant.supportsFixedContextCap {
                let recommendedContext = mlxStreamedVariant.recommendedContextTokens()
                if selectedContextTokens != recommendedContext {
                    selectedContextTokens = recommendedContext
                    MLXStreamedInstall.setContextTokens(recommendedContext, for: mlxStreamedVariant)
                    changed = true
                }
            }
        } else if let streamedVariant {
            let recommendedSlots = streamedVariant.recommendedExpertCacheSlots()
            if selectedExpertCacheSlots != recommendedSlots {
                selectedExpertCacheSlots = recommendedSlots
                StreamedMoERuntimeSettings.setExpertCacheSlots(recommendedSlots, for: streamedVariant)
                changed = true
            }
            let recommendedContext = streamedVariant.recommendedContextTokens()
            if selectedContextTokens != recommendedContext {
                selectedContextTokens = recommendedContext
                StreamedMoERuntimeSettings.setContextTokens(
                    recommendedContext, for: streamedVariant.modelID)
                changed = true
            }
        }
        if changed {
            chat.runtime.streamedModelSettingsDidChange(for: streamedModelID)
        }
    }

    private static func storage(_ bytes: UInt64) -> String {
        ByteCountFormatter.string(fromByteCount: Int64(clamping: bytes), countStyle: .file)
    }
}

private struct DownloadModeCard: View {
    let icon: String
    let tint: Color
    let title: String
    let subtitle: String
    let badges: [String]
    let selected: Bool
    let accessibilityIdentifier: String
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            HStack(spacing: 14) {
                Image(systemName: icon)
                    .font(.system(size: 19, weight: .semibold))
                    .foregroundStyle(.white)
                    .frame(width: 44, height: 44)
                    .background(Circle().fill(tint))

                VStack(alignment: .leading, spacing: 5) {
                    Text(title).font(Studio.rowTitle)
                    Text(subtitle)
                        .font(Studio.body13)
                        .foregroundStyle(Color.subtitleGray)
                        .fixedSize(horizontal: false, vertical: true)
                    HStack(spacing: 6) {
                        ForEach(badges, id: \.self) { badge in
                            CapsuleBadge(text: badge, tint: tint)
                        }
                    }
                }

                Spacer(minLength: 8)
                Image(systemName: selected ? "checkmark.circle.fill" : "circle")
                    .font(.title3)
                    .foregroundStyle(selected ? tint : Color.secondary)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .contentShape(Rectangle())
            .studioCard(stroke: selected ? tint : .cardStroke, padding: 14)
        }
        .buttonStyle(.plain)
        .accessibilityIdentifier(accessibilityIdentifier)
        .accessibilityValue(selected ? "Selected" : "Not selected")
    }
}

#Preview("MoE download choices") {
    ModelDownloadOptionsSheet(model: ModelCatalog.model(
        for: StreamedMoEInstall.standard.sourceRepoID)!)
        .environment(ChatController())
}
