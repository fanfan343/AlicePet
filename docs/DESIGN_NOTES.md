# AlicePet · 研发备忘录与生态调研（Design Notes & R&D Backlog）

> 本文件聚焦**待排查的已知问题、待打磨的图形/物理/交互研发课题**与**外部开源生态调研（含协议核查）**。  
> 已落地架构见 [ARCHITECTURE.md](ARCHITECTURE.md)；实时多模态 Agent 编排与硬指标规范见 [AGENT_ORCHESTRATION.md](AGENT_ORCHESTRATION.md)；里程碑进度见 [ROADMAP.md](ROADMAP.md)。

---

## 1. 摄影合成与三渲二（NPR）打磨清单

> 现状：`Core/PhotographyStyle.swift` + `Spatial/PhotographyPostProcessor*.swift` 已上线首批 4 档日常一键预设与 `.cube` 3D LUT 加载，默认关闭 0 显存。

### 1.1 近期必修根因（视觉验收反馈）
1. **画面偏灰 / 低对比度（色空错配根因）**：
   - 原因：`VRMMetalKit` 输出 sRGB 编码的 `.bgra8Unorm`，初版 Shader 直接在 sRGB 数值上执行线性 AgX 压缩与 `0.72` Bloom 阈值，导致暗部抬灰、明亮背景整片起雾。
   - 治本方案：后处理入口先转 `sRGB → Linear`（`pow(rgb, 2.2)`），在线性空间完成高光提取与黑位锚定的电影感 S-Curve，出口再 `Linear → sRGB`。
2. **彩条光棱镜色散增强**：
   - 保持**窄而精致（2–4px 垂直锐度）**避免廉价泛滥，参考 `gokayfem/glsl-studies`（MIT）`optics/lib/` 的变形镜头与衍射光栅公式，在暖香槟金主核两侧加入细腻的光谱棱镜色散（暖金 → 珊瑚粉 → 淡品红 → 极细青蓝尾翼），提升高光触发清晰度。

### 1.2 进阶三渲二（NPR）与摄影扩展（Backlog）
原则：**不重造渲染器**，在 `VRMMetalKit`（MToon 1.0）基础上用 20% 改动换取 80% `lilToon` / 二游成片质感：
- **离线 Face Normal Transfer（零 Shader 改动）**：在 Blender 转换阶段为面部 Mesh 烘焙球形平滑法线写入标准 VRM，消除侧光下鼻梁与脸颊三角脏影。
- **`lilToon` 灵魂增强（`lookdev.json` sidecar + 约 60 行 MSL）**：重点还原 4 项核心特性：双段阴影与阴影交界色（`_Shadow2ndColor` / `_ShadowBorderColor`）、暗部压暗边缘光（`_RimShadeColor`）、双层 MatCap + 遮罩、描边宽度遮罩（`_OutlineWidthMask`）。
- **轻量调参面板（阶段 B，按需）**：预设稳定好用后，再按需提供轻量原生 `NSPanel` 与 JSON 配方导出。
- **Apple 原生 `MetalFX`**：作为 M1 免费 DLSS 平替，用于 3DGS 拖拽或重摄影预设提帧降耗。

### 1.3 摄影 × VFX 融合方向（独立摄影模式构想）
> 核心判断：未来的**独立摄影模式（Photography Mode）**不应另起一套渲染器，而是与 Agent 编排**复用完全相同的统一原语**，Agent 与用户在同一套声明式配方上取景。

- **统一原语（四件套）**：
  - **(a) 光与调色**：`PhotographyPostProcessor` 的灯光 / 自动 IBL / `.cube` 3D LUT / 档位化 DoF；
  - **(b) V2 3D 深度遮挡氛围 VFX**：`ManekiVFX` 的硬件深度遮挡粒子层（体积光柱、浮尘、花瓣、雨丝）；
  - **(c) V1 模型轮廓光晕**：模型剪影（Silhouette）驱动的 Rim Aura，作为摄影主体的边缘叙事光；
  - **(d) C8 软镜头取景**：软聚焦的镜头构图与自动景别收束。
- **产物形态：`Look Recipes`（番剧摄影棚）**：把上述 (a)–(d) 编排为一份声明式 JSON 配方（镜头 / 光位 / LUT / VFX 层 / 轮廓光 / 构图），一键复现「番剧名场面」质感。
- **架构收益**：摄影模式与 Agent 编排共用**同一条统一渲染管线**，配方可互相调用、可导出、可回归验证；避免摄影侧与 Agent 侧各写一套后处理导致视觉不一致与双份维护成本。

---

## 2. 通用模型生态与已知模型排查项

原则：**3D 人形运行时死守标准 VRM 1.0 + `.vrma` + `ModelProfile`**，所有外部 3D 格式通过离线/按需转换器接入；2D 骨骼通过 `Body/AvatarRendererProtocol` 按需挂接。

### 2.1 `Repi_1.02` 转换复盘（本地工具 `tools/vrc_to_vrm.py`，不入主仓 Git）
- ✅ **颜色与材质偏差已治本修复**：补齐了 `lilToon` 多层贴图在 Linear 空间下的正确合成（`_Main2ndTex`/`_Main3rdTex` 的丝带/瞳色/双马尾挑染/指甲染色 + `Hair_MatCap1_Mask` 额前红/蓝月牙 + 512px 法线贴图 + 细描边 + 暗部克制抬底），两套配色均回落至 ~11.9MB 并与 Booth 官方展示图高度一致。
- ✅ **衣服与动态骨骼识别已治本修复**：废弃脆弱关键词表，改为「Humanoid 补集全量结构扫描 + 容器骨解包（`Jacket_root`/`Chest_root`/`Head_root`/`Arm_root`/`Spine_root`）+ 分支递归」，将漏检的外套下摆 10 条链、胸前垂带、蕾丝头饰、背包/翅膀/腿饰全部纳入（32 → 54 条 SpringBone + 12 个胶囊/球碰撞体），并调软袖口长丝带重力自然垂落。
- ✅ **v4「满血」升级（表情与换装全量打通）**：`Repi_1.02` 补齐 **52/52 ARKit `PerfectSync=full`**；注册作者 CHIYU 官方 **14 条 `FaceEmote` 配方**并对齐 VRM 预设回落（PerfectSync 全量时自动去重叠）；**12 项官方换装开关**全量接入（含 `Head_dress_ribbon` 头饰蝴蝶结、`Leg_socks` 长筒袜）；**54 条 SpringBone** 链全量识别；非 ARKit 自定义表情经 `AssetRecipeStore` 通用发现自动进表情菜单，标题由 `ModelProfile.customExpressionTitles` 本地化。

### 2.2 各生态转换路线

| 生态 | 现状与路线 | 下一步关键点 |
| :--- | :--- | :--- |
| **Booth / VRChat (`.unitypackage`)** | ✅ `tools/vrc_to_vrm.py` 已零 Unity 跑通（本机 Blender 5.x + `VRM-Addon`），产出 `Repi_1.02` 双配色与 `profiles/repi.json` | ① ✅ `Repi_1.02` 颜色与衣服/骨骼/表情识别已全部修复（见 2.1 v4 复盘）；<br>② 自动导出 `.prefab` 中 `VRCPhysBone` 限位与碰撞体至 `physics.json`；<br>③ 自动生成 `ModelProfile` 换装菜单与 `.anim → .vrma`；<br>④ 导出 `lilToon` 核心参数至 `lookdev.json` |
| **MMD (`.pmx` / `.vmd`)** | 基于 Headless Blender + `blender_mmd_tools` + `VRM-Addon` 探索 | 补齐 `D`-bone / 捩骨权重合并、刚体自动分流、日语 Morph → VRM/ARKit 映射、`.vmd` → `.vrma` |
| **Live2D (`.moc3`) / Inochi2D (`.inx`)** | 远期预留第二渲染后端 | Live2D 提供 `CubismRenderer_Metal`（`libLive2DCubismCore.a` 闭源不可入仓）；Inochi2D 为 BSD-2 全开源且支持 Metal，可作为 3D Billboard 进入 Mode 2 享受硬件深度遮挡 |

---

## 3. 防穿模与二次元物理（三层递进路线）

- **Tier 1（✅ 已落地）**：`Body/AutoColliderBuilder.swift` 复用 `VRMMetalKit` 内置 GPU 平面碰撞器注入地板防穿地，并自动扫描腰下裙摆半径推导 ArmIK 安全锥。
- **Tier 2（近期）**：在 `tools/vrc_to_vrm.py` 保留 Booth `.prefab` 的 `VRCPhysBone` 限位（Angle / Hinge / Polar）与碰撞器元数据至 `physics.json` sidecar。
- **Tier 3（远期终极轻量方案）**：在 `Body/` 实现约 300 行纯 Swift/Metal **XPBD（Extended Position Based Dynamics）解算器**，支持邻链横向防裙摆劈叉约束、角度限位、胶囊/平面连续防穿透与固定子步（30/60fps 手感一致，M1 耗时 `< 0.05ms`）。

---

## 4. 实时交互防无聊原则：连续物理触碰 × 情绪演化 × 大脑接管

> 关键洞察：单纯的“点击触发固定程序化动画”本质是**按键播片**，玩 3 次就会因 100% 可预测而无聊。真正有活人感的交互必须让以下三层咬合：

1. **底层连续动力学手感（非离散播片）**：
   - Humanoid 骨骼胶囊体射线检测（对所有 VRM 通用，区分悬停、轻戳、抚摸、轻拽）；
   - 鼠标 3D 投影化身 `VRMMetalKit` 原生 GPU 隐形球碰撞体（`VRMColliderShape.sphere`），光标滑过即可真物理拨动刘海、双马尾、丝带与裙摆；
   - 鼠标速度/力度连续驱动弹簧冲量（`HierarchicalLookAtController`）与 2-Bone IK / FABRIK，每次力度和角度不同，姿态自然微变。
2. **中层状态与耐受度演化**：
   - 触碰部位、频次、持续时长写入 `EmotionStateMachine` 与短期耐受度——第 1 次惊讶、第 3 次害羞躲开、连戳太多次真生气皱眉，同一动作在不同情绪基线下表现不同。
3. **上层大脑意识接管**：
   - 底层仅处理 `0–300ms` 条件反射；持续交互上报为感官事件给 Agent 大脑，由角色自主开口吐槽、把偏好/习惯记入 `MEMORIES.md`，或在画中世界起身走开躲避。

> **🗓️ Backlog（明确延后，未排期）· 可选摄像头 Presence 感应**
> 前置条件：用户主动开启 `HeadParallaxTracker` 摄像头视差（默认关闭、0 占用）。开启后可零新增开销复用 20Hz `Vision` 人脸框，兼职「离席降帧省电」与「凑近屏幕害羞/注视微反馈」。用户未开启前不预占任何资源、不进入排期。

---

## 5. 程序化特效引擎（VFX）· ⚠️ 动手扩建前待做第一性原理复盘

> 现状：`Spatial/ManekiVFXTypes/Compiler/Renderer.swift` 已纯 Swift 零修改跑通 5 个 MIT `maneki-vfx/0` 示例（含 3D 硬件深度遮挡与 2D 混合，单特效编译 200–320ms）。

**下一步动作（先讨论再写代码）**：
- 在继续给 `ManekiVFX` 加多特效并发、骨骼锚点、GPU 钳位与 `AvatarBodyFacade` 接口之前，先做一轮**第一性原理复盘**：厘清 AlicePet 的 VFX 系统到底服务于什么场景（情绪反馈 / 氛围天气 / 对话演出）、是否应该押注通用 JSON→MSL 编译器还是分层原语、以及它与 `PhotographyPostProcessor` / `glsl-studies` 公式库的清晰边界。

---

## 6. 外部生态轮子调研与开源协议核查

| 项目 / 技术 | 协议 | 核心价值与 AlicePet 采纳结论 |
| :--- | :---: | :--- |
| **`francosae/maneki-vfx`** | MIT | **已跑通原型（待第一性原理复盘深化方向）**。声明式 `maneki-vfx/0` JSON 节点图 + 无模拟解析时间粒子（Formula-of-Time）。 |
| **`gokayfem/glsl-studies`** | MIT | **定位为开发期图形学配方字典**（454 份 GLSL 光学/材质/VFX 研究）。不整库引入、不裸喂运行时 LLM；按需挑选光学色散/SDF 公式在开发期翻译为轻量 MSL 原语。 |
| **`sola1039/HAST-SEC` & `ReflexBody`** | `hast-sec-noncommercial-0.1`（非商用） | **不替换 ARDY**。`v0.1` 为单人说话动捕 48 码本 + 0.8B 意图路由，泛化远弱于 ARDY；其 `v9_control.json` 的分部位 One-Euro 平滑与 `ReflexBody`（MuJoCo WASM + RL 受拉平衡）的连续物理交互理念值得借鉴，但协议非商用且不直接搬运。 |
| **TypeSafe `Jev` / `wfzyx/von`** | 商用 / 开源 | **System-1 灵感**。`<15ms` 非自回归概率决策（`Choice`/`Score`/`Noul`），适合未来承担高频低熵直觉反应与互动节拍，与 System-2 LLM 分工。 |
| **`egoist/mygo`** | MIT | **仅借鉴动效美学**。用 **Apple 原生 SwiftUI + CoreText** 复现其克制物理弹簧 Motion Token，不嵌入 Go 运行时。 |
| **`HIIIOCG/Yugo-BlenderVtubingTools`** | **GPL-3.0** | **⚠️ 强传染协议，严禁抄写代码**。仅可通过外部 VMC 协议跨进程联动学习。 |
| **`MuJoCo`** + **`NVlabs/ProtoMotions`** | Apache-2.0 | **明确边界**：适合刚体自穿模与家具物理碰撞，**不适合**二次元头发/裙摆软物理（仍坚持 GPU 碰撞体 → 轻量 Metal XPBD）。 |
| **`Effekseer`** | MIT | 成熟日系 3D 粒子工具且自带 Metal 后端，若未来需要美术手调复杂日系特效可作备选。 |
| **`ISF` (`ISFMSLKit` / `VVMetalKit`)** | MIT/BSD | macOS Metal 实时滤镜生态，可作为摄影后期扩展滤镜格式参考。 |
| **`RiveRuntime`** | MIT | 支持 SwiftPM + Metal，若未来需要高频矢量 2D 情绪气泡/微动效可直接复用。 |
| **Apple `MetalFX`** | Apple SDK | 系统原生零依赖超分，后续可用于 3DGS / 重摄影预设提帧降耗。 |
| **`ruyo/Chiffon`** | MIT | UE 5.8 C++/HLSL Async Compute GPU XPBD 布料/头发模拟（含胶囊碰撞与顶点遮罩）；不可直接接入 Swift/Metal，仅作 Tier 3 自研 Metal XPBD 的干净 MIT 数学参考。 |
| **`Zeyu "Steve" Zhang` / `AIGeeksGroup` 系列** | 多为 CUDA-only，不可直接跑在 M1，但核心数学/范式值得白嫖 | 精选：`MotionVLA`（MIT，动作浮空 `F-Float` / 滑步 `F-Slide` / 抖动 `Jitter` 回归质检）、`VolSplat`（MIT，体素归桶实现 3DGS 免训练减重）、`FlashMo`（SO(3) 几何插值）、`DragMesh`（无 LICENSE，仅学对偶四元数公式）、`ReCA`/`EvoVLA`/`WorldAttention`/`DontAbuseRL`（外置状态、几何真值验收、热温冷三级记忆、零 RL 脚手架纪律）。 |

---

## 7. 近期已定位待修与收口队列

> 以下 6 项均已定位根因或明确改动点，按「先修根因、再补路由、最后清仓」顺序收口。

1. **修复画中世界 VRM 1.0 角色斜飘且双击重置无效 Bug**
   - 根因：`PetController+PictureWorld.swift` 中 `applyPictureWorldRootTransform()` 用 rest 覆写所有 `parent == nil` 节点，抹掉了 VRM 1.0 作为根节点的 Hips 旋转与位移；
   - 改法：改为**左乘叠加当前动画姿态**，不再覆盖动画结果。
2. **修复 `profiles/repi.json` 键名并维护日志信噪比**
   - 键名应匹配 `ModelProfile.swift` 的 `modelNameHints` 等字段，恢复 Repi 10 项换装开关；
   - `alicepet.log` 信噪比：补双击重置日志、对 ARDY 连续相同 Idle Chunk 降噪。
3. **打通 Mode 2 画中世界 C8 软镜头聚焦**：骨骼投影驱动 `canvasZoom` + `canvasPanUV`，鼠标一碰立刻还权。
4. **`AnimationMixer` 补齐 ARDY 坐姿上半身遮罩**：C1/C2 正交，坐着触发 ARDY 不强行拉站。
5. **收口工具链与路由**：`.gitignore` 排除本地转换脚本（`tools/vrc_to_vrm.py`、`tools/pmx_to_vrm.py`），并同步新控制路由（`/ardy lifecycle`、`/vfx`、`/camera/focus`）到 `services/bridge/alicepet_mcp.py`。
6. **新增轻量 `Core/PerformanceProfiler`**：CPU 五段耗时 + Metal GPU 计时 + VRAM 占用 + 子进程 RSS，P95 环形缓冲统计；对外暴露 `GET /perf`，仅在按需打开的 DevLab 面板中展示，默认零常驻开销。
