import Foundation

// MARK: - JSON Recipe Models

struct AliceAssetRecipes: Codable {
    let source: String
    let expressions: [ExpressionRecipe]
    let hands: [HandRecipe]
    let outfits: [String: OutfitRecipe]
    let poses: [String: PoseRecipe]
}

struct ExpressionRecipe: Codable {
    let id: String
    let label: String
    let morphs: [String: Float]
}

struct HandRecipe: Codable {
    let id: String
    let label: String
    let left: [String: Float]
    let right: [String: Float]
}

struct OutfitRecipe: Codable {
    let morphs: [String: Float]
    let nodes: [String: Bool]
    let boneEulers: [String: [Float]]
}

struct PoseRecipe: Codable {
    let muscles: [String: Float]
    let propPositions: [String: [Float]]
    let propEulers: [String: [Float]]
}

// MARK: - High-level Pet State Enums

enum PetPoseMode: String, CaseIterable {
    case stand = "stand"
    case sit = "sit"
    case crouch = "crouch"
    case prone = "prone"
    case afkBook = "afk_book"
    case afkTea = "afk_tea"

    var displayTitle: String {
        switch self {
        case .stand: return "原版站立 (Stand)"
        case .sit: return "原版坐姿 (Sit)"
        case .crouch: return "原版蹲姿 (Crouch)"
        case .prone: return "原版趴卧 (Prone)"
        case .afkBook: return "原版 AFK 浮空阅读 (Book + Tea)"
        case .afkTea: return "原版 AFK 茶会 (Tea Set)"
        }
    }

    var authorClipID: String {
        switch self {
        case .stand: return "stand"
        case .sit: return "sit_action"
        case .crouch: return "crouch"
        case .prone: return "prone"
        case .afkBook, .afkTea: return "afk_loop"
        }
    }
}

enum HandGesturePreset: String, CaseIterable {
    case natural = "natural"
    case idle2 = "idle2"
    case open = "open"
    case fist = "fist"
    case peace = "peace"
    case point = "point"
    case rock = "rock"
    case thumbsUp = "thumbs_up"
    case gun = "gun"

    var displayTitle: String {
        switch self {
        case .natural: return "自然放松 (Natural)"
        case .idle2: return "微蜷待机 (Idle)"
        case .open: return "张开手掌 (Open)"
        case .fist: return "握拳 (Fist)"
        case .peace: return "剪刀手 / 比耶 (Peace)"
        case .point: return "食指指向 (Point)"
        case .rock: return "摇滚手势 (Rock)"
        case .thumbsUp: return "竖大拇指 (Thumbs Up)"
        case .gun: return "比枪手势 (Gun)"
        }
    }
}

enum HairStyleOption: String, CaseIterable {
    case styleA = "HairStyleA"
    case styleB = "HairStyleB"
    case styleB2 = "HairStyleB2"

    var displayTitle: String {
        switch self {
        case .styleA: return "发型 A (默认长发)"
        case .styleB: return "发型 B (盘发/收束 A)"
        case .styleB2: return "发型 B2 (盘发/收束 B)"
        }
    }
}

struct OutfitState: Equatable {
    var disabledToggleIDs: Set<String> = []
    var hairStyle: HairStyleOption = .styleA

    func isEnabled(_ id: String) -> Bool {
        !disabledToggleIDs.contains(id.lowercased())
    }

    mutating func setEnabled(_ id: String, _ enabled: Bool) {
        let key = id.lowercased()
        if enabled {
            disabledToggleIDs.remove(key)
        } else {
            disabledToggleIDs.insert(key)
        }
    }

    mutating func toggle(_ id: String) {
        setEnabled(id, !isEnabled(id))
    }
}
