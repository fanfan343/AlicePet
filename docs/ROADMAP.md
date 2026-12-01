# AlicePet 路线图（ROADMAP）

> 原则：**原生极轻、大脑与身体解耦、先验主线闭环再逐项打磨。**  
> 配套文档：[架构总览 ARCHITECTURE](ARCHITECTURE.md) · [多模态编排规范 AGENT_ORCHESTRATION](AGENT_ORCHESTRATION.md) · [研发备忘 DESIGN_NOTES](DESIGN_NOTES.md)

---

## 四种产品形态（4 Modes）
- **Mode 1 · 普通桌宠模式**：透明置顶陪伴，支持视角交互、换装、表情、摄影风格与裸眼 3D 视差（✅ 已上线）
- **Mode 2 · 画中世界（Picture-World）**：2D 插画/照片（及空透明舞台）+ 硬件深度遮挡 + 可选 3DGS 立体视差 + A* 避障 + VLM 自主识座落座（✅ 核心完成）
- **Mode 3 · 原生流式对话面板**：Apple 原生 SwiftUI 独立/浮层对话窗，共享同一份会话、记忆与多模态编排（📐 设计已定稿，见 [AGENT_ORCHESTRATION.md](AGENT_ORCHESTRATION.md)）
- **Mode 4 · 纯状态栏极简模式**：无窗口仅顶部状态栏图标，后续挂载 Todo / 剪贴板 / AI 额度 / 系统状态小工具（🗓️ 预留规划）

---

## Stage 1–4：身体、渲染、动捕与画中世界（✅ 已完成）
- [x] macOS 原生 Swift + Metal + `VRMMetalKit` 4× MSAA 渲染、透明桌宠、换装/发型、独立道具与自动化视觉回归闭环
- [x] 三层动画混合器 `AnimationMixer`（原版 Unity 肌肉动画 + 0.35s SLERP + Layer 1 头部微动 + Layer 2 下脸/上脸/视线三轨解耦）
- [x] 按需进程外子服务：ARDY Mini（20fps 文本动作 + 比例 2-Bone Arm IK）、Audio2Face-3D v2.3.1 Claire（10 维原生情绪 + 52 ARKit）、LAM 极速口型、MediaPipe 精捕 + VMC/OSC
- [x] 画中世界（Mode 2）：Apple Depth Pro 2 原生 Core ML ~1.5s 零 Python 建房 + 可选 3DGS（`Apple SHARP` + `SplatIO`）立体视差与 60 FPS 静态缓存 + 二次曲面地面 + 2D 可走网格 + A* 避障落座

---

## Stage 5：Harness 大脑底座与「虚拟生命」闭环（✅ 已完成）
- [x] **控制桥与统一日志**：`AvatarBodyFacade` + `LocalControlServer`（Apple `Network.framework`）+ `services/bridge/alicepet_mcp.py`（纯 stdlib MCP 桥）
- [x] **ZeroClaw 底座与两段式记忆**：接入 `ZeroClaw`（Rust <5MB）+ AnySoul 风格 Heartbeat / `TODO.md` + Animama 两段式 Markdown 记忆（`SOUL.md` / `PROFILE.md` / `MEMORIES.md` / `episodes/`）
- [x] **连续情绪惯性状态机**：`EmotionStateMachine.swift`（8 组对立情绪轴指数衰减回基线）
- [x] **VLM 自主观察与 ARDY 联动验收**：LLM 主动看图观察房间、更新情绪与表情、触发 ARDY 20fps 动作并写入当日情景记忆

---

## Stage 6：表现力深化、通用生态与实时多模态闭环（🚧 进行中）

### 已完成
- [x] **标准 `.vrma` 动画 + 说话手势节拍**：复用 `VRMMetalKit` 原生 `VRMAnimationLoader` + Layer 1 `SpeechGestureLayer`
- [x] **画中模式空透明舞台 & VLM 零预设自主识座**：支持 `"empty"` 0 场景显存舞台；在无预设锚点房间内完成 `observe_scene → register_anchors(u, v) → walk_and_sit` 端到端验收
- [x] **6 层单向架构与通用 VRM 解耦**：`Core/ → Body/ → Spatial/ → Drivers/ → AgentBridge/ → App/`、`AppPaths`、`ModelProfile`、3DGS 点云自对齐地板 + 60 FPS 缓存、极简 4 组原生菜单
- [x] **动态帧率省电策略**：`FramePacingPolicy`（互动/AI 流/3DGS/头追 60fps、静止 30fps、低电量 20fps、遮挡/最小化 0fps 暂停）
- [x] **鲜活具身与视觉拓展（首版已验收）**：
  - 反绑层级全身注视（`HierarchicalLookAtController`，背身平滑退出）+ 非对称生理呼吸与站姿重心微晃（`PoseController`）
  - ParaPeek 风格 Apple 原生 `Vision` 裸眼 3D 视差（`HeadParallaxTracker`，默认关闭 0 占用）
  - 通用防穿模 Tier 1（`AutoColliderBuilder`：GPU 地板平面碰撞器 + 自动裙摆半径推导）
  - 零 Unity Booth VRChat 转换器（`tools/vrc_to_vrm.py` + `profiles/repi.json`）
  - 原生 Metal 日常一键摄影风格预设与 `.cube` LUT（`PhotographyPostProcessor`，默认关闭 0 显存）
  - 纯 Swift `maneki-vfx/0` JSON → Metal MSL 编译器与 2D/3D 渲染器原型（`ManekiVFXCompiler/Renderer` + `vfx/*.vfx.json`）

- [x] **情绪同步、目光生命感与硬件保护（已落地）**：
  - `EmotionStateMachine` → `LocalAudioFaceService` 说话中情绪实时同步；`HierarchicalLookAtController` 鼠标静止 >4s 目光自然收回 + 自主随机扫视；通用非 ARKit 自定义表情自动发现（`AssetRecipeStore` + `ModelProfile.customExpressionTitles`）
  - ARDY 过热 DDIM 步数背压（`ProcessInfo.thermalState` → `LocalArdyService` → `services/ardy/ardy_vmc.py`）；CoreML 建房期间 `FramePacingPolicy.isHeavyComputeActive` 把渲染限流至 15 FPS

### 进行中 / 近期收口
- [ ] **摄影与 VFX 收口上线**：修复摄影后处理 `sRGB → Linear` 防发灰与窄锐彩虹拉丝；升级 `ManekiVFX` 支持多特效并发、骨骼锚点、GPU 安全硬钳位，并接入 `AvatarBodyFacade` / MCP
- [ ] **Mode 3 原生 SwiftUI 流式对话面板 + 实时多模态编排**：按 [AGENT_ORCHESTRATION.md](AGENT_ORCHESTRATION.md) 落地 `turn_epoch` 打断取消、`Intent + Lease` 确定性归约、Audio PTS / 阅读游标同步、Top-K 能力索引、16GB 统一内存 LRU 治理与 MyGo 风格弹簧流式对话 UI
- [ ] **本地语音通话闭环**：`SenseVoice-Small` / `Parakeet` STT + Pipecat `Smart Turn` 语义断句 + `Pocket TTS` / 在线 TTS → Audio2Face-3D 实时口型

---

## Stage 7+：深度画质、物理与远期形态（💡 Backlog）
- [ ] **二次元三渲二（NPR）深化**：Blender 离线 Face Normal Transfer + `lilToon` 扩展参数侧车（双段阴影/交界色/暗部边缘光/双 MatCap/描边遮罩）+ Apple `MetalFX` 超分
- [ ] **二次元物理进阶**：保留 `VRCPhysBone` 限位元数据 → ~300 行纯 Swift/Metal XPBD 软物理（防裙摆劈叉、固定子步、连续防穿模）
- [ ] **更广泛模型生态**：完善 MMD（`.pmx`/`.vmd`）自动化转换，探索 Live2D / Inochi2D 作为按需 2D 后端
- [ ] **Mode 4 状态栏小工具与创意联动**：Todo / 剪贴板 / 额度面板、XR Animator 画中互动、参考 Folia 的后台音乐状态联动动画
