# profiles/ · VRM 模型适配配置目录

本目录用于存放不同 VRM 模型的**外置适配配置**（`ModelProfile`，如换装开关、发型规则、大裙摆 IK 安全锥、手部碰撞体过滤与默认机位偏移等），让主程序保持通用，不把特定模型的节点名写死在 Swift 代码里。当前已内置 `alice.json`、`repi.json`，加载任意未配置 VRM 时自动命中 `generic` 降级配置。

## 可选字段 `"customExpressionTitles"` · 非标准表情自动发现与本地化标题

`ModelProfile` 支持可选字段 `"customExpressionTitles"`（`[string, string]` 映射）：任意 VRM 内置的**非 ARKit 自定义表情**（如 Booth 作者自带的 `FaceEmote` Morph）会被 `AssetRecipeStore` **自动发现**并注册进原生表情菜单，无需逐模型手工登记；此字段仅用于为这些表情**声明本地化显示标题**。

- **不写该字段也完全可用**：未声明的键自动回退为人性化命名（如 `soft_smile` → `Soft Smile`）。
- 示例（摘自 `repi.json`，作者 CHIYU 的日文 FaceEmote 以中文标注展示）：

```json
{
  "customExpressionTitles": {
    "jito": "死鱼眼 (ジト目)",
    "soft_smile": "猫嘴微笑 (微笑み)",
    "wink_r": "右眼 Wink",
    "sparkle": "星星眼 (きらきら)"
  }
}
```

- **入 Git**：纯文本配置文件（`*.json` / `*.yaml`）和说明文档。
- **不入 Git**：任何 `.vrm`、`.glb`、贴图等大型或第三方授权二进制资产。
