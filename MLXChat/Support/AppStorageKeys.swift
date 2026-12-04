import Foundation

/// Central registry of UserDefaults keys and their defaults.
enum Keys {
    static let selectedModelID = "selectedModelID"
    static let personalizationInstructions = "personalization.instructions"
    static let personalizationTemperature = "personalization.temperature"
    static let promptPreset = "prompt.preset"
    static let autoUnloadMinutes = "autoUnloadMinutes"
    static let appearance = "appearance"
    static let sidebarCollapsed = "sidebarCollapsed"
    static let thinkingEnabled = "thinking.enabled"
    static let thinkingEffort = "thinking.effort"
    static let customModels = "customModels"
    static let streamedModelBookmarks = "streamedModelBookmarks"
    static let managedStreamedModelEnabled = "streamedModel.managed.enabled"
    static let managedStreamedModelPreferences = "streamedModel.managed.preferences"
    static let streamedModelContextTokens = "streamedModel.runtime.contextTokens"
    static let streamedModelExpertCacheSlots = "streamedModel.runtime.expertCacheSlots"
    static let mlxStreamedExpertCacheSlots = "mlxStreamed.runtime.expertCacheSlots"
    static let mlxStreamedExpertCacheSlotsByModel = "mlxStreamed.runtime.expertCacheSlotsByModel"
    static let streamedModelExpertCacheSlotsByModel = "streamedModel.runtime.expertCacheSlotsByModel"
    static let streamedModelContextTokensByModel = "streamedModel.runtime.contextTokensByModel"
    static let enabledMLXStreamedModelIDs = "mlxStreamed.enabledModelIDs"
    static let disabledMLXSourceModelIDs = "mlxStreamed.disabledSourceModelIDs"
    static let turboQuantKVEnabled = "performance.turboQuantKV"
    static let speculativeDecodingEnabled = "performance.speculativeDecoding"

    enum Defaults {
        /// Apple Intelligence: the only engine guaranteed present on a fresh
        /// install. A local model becomes the selection only when the
        /// user picks it, and that choice persists across launches.
        static let selectedModelID = appleIntelligenceEngineID
        static let personalizationTemperature = 0.4
        static let autoUnloadMinutes = 10
        /// "system" | "light" | "dark"
        static let appearance = "system"
        static let sidebarCollapsed = false
        static let thinkingEnabled = true
        static let thinkingEffort = "high"
        static let streamedModelContextTokens = 4_096
        static let streamedModelExpertCacheSlots = 16
        static let turboQuantKVEnabled = true
        static let speculativeDecodingEnabled = true
    }
}

/// Engine id for the built-in Apple Intelligence engine.
let appleIntelligenceEngineID = "apple-intelligence"
