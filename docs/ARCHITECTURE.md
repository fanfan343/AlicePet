# AlicePet · 系统架构总览（Architecture）

> 原则：**原生极轻、大脑与身体彻底解耦、6 层单向依赖、协议统一、全链路可观测。**  
> 配套文档：[路线图 ROADMAP](ROADMAP.md) · [多模态编排规范 AGENT_ORCHESTRATION](AGENT_ORCHESTRATION.md) · [研发备忘与生态调研 DESIGN_NOTES](DESIGN_NOTES.md) · [协作规范 AGENTS](../AGENTS.md)

---

## 1. 四种产品形态（4 Modes）

| 模式 | 形态与定位 | 用户交互边界 | 当前状态 |
| :--- | :--- | :--- | :--- |
| **Mode 1 · 普通桌宠模式** | 透明无边框置顶窗，常驻桌面陪伴挂机 | 轨道旋转、平移、滚轮缩放、双击复位、可选裸眼 3D 视差 | ✅ 已上线 |
| **Mode 2 · 画中世界（Picture-World）** | 2D 插画/照片（或空透明舞台）+ 硬件深度遮挡 + 可选 3DGS 立体视差 + A* 避障 | **仅滚轮缩放、中键/右键观察视差、双击复位**；一切主动走动/落座/动作均由 LLM 决策或空闲维持 | ✅ 核心完成 |
| **Mode 3 · 原生流式对话面板** | Apple 原生 SwiftUI 独立/浮层对话窗（非 WebView） | 共享同一份会话、记忆与多模态动作/特效编排（详见 [AGENT_ORCHESTRATION.md](AGENT_ORCHESTRATION.md)） | 🗓️ 设计已定稿 |
| **Mode 4 · 纯状态栏极简模式** | 无桌面窗口，仅 macOS 顶部状态栏图标 | 后续挂载快捷小工具（Todo / 剪贴板 / AI 额度 / 系统状态） | 🗓️ 远期预留 |

---

## 2. 总体分层架构（大脑 / 记忆 / 协议 / 身体）

```text
                外部入口（手机 IM / 终端 / 其他 MCP Harness / 未来 Mode 3）
                                          │
                                          ▼  (共享同一份会话与记忆)
┌──────────────────────────────────────────────────────────────────────────────┐
│  大脑与网关底座：ZeroClaw（原生 Rust 单二进制，<5 MB 常驻，可随时替换）          │
│  ├── 多模型 Provider + Heartbeat（AnySoul 风格低频自主心跳）                   │
│  ├── 纯 Markdown 两段式记忆（soul/，零向量库）                                 │
│  │     • SOUL.md        灵魂、人设、行动准则                                   │
│  │     • PROFILE.md     用户画像与偏好                                         │
│  │     • MEMORIES.md    长期关系记忆（带热度与时间）                            │
│  │     • TODO.md        她自己的自主计划与待办                                 │
│  │     • episodes/      每日情景流水账（两段式写入 → 定期折叠反思）              │
│  └── MCP Client / Gateway（挂载 alicepet_mcp）                                │
└───────────────────────────────────────┬──────────────────────────────────────┘
                                        │  标准 MCP（stdio JSON-RPC）
                                        ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│  极薄桥接层：services/bridge/alicepet_mcp.py（纯 Python 标准库，零外部依赖）    │
│  • 通用协议解耦：可被 ZeroClaw 或任意其他支持 MCP 的 Agent Harness 挂载         │
│  • 冲突仲裁原则：任何状态冲突均以 AlicePet 本体当前权威状态为准                  │
└───────────────────────────────────────┬──────────────────────────────────────┘
                                        │  127.0.0.1:39550 本地 JSON HTTP
                                        ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│  原生身体与渲染引擎：AlicePet.app（Swift 6 + Metal + VRMMetalKit，6 层单向架构）│
│  ├── AgentBridge  AvatarBodyFacade + LocalControlServer (Network.framework)  │
│  ├── Drivers      VMC/OSC + Vision 裸眼视差 + 按需子服务生命周期管理            │
│  ├── Spatial      Depth Pro 2 CoreML + 3DGS MRT 缓存 + A* + ManekiVFX + 摄影 │
│  ├── Body         三层 AnimationMixer + 反绑 LookAt + 呼吸 + AutoCollider     │
│  ├── Core         FramePacingPolicy + ModelProfile + AppPaths + 灯光/摄影预设 │
│  └── 统一日志      ~/Library/Logs/AlicePet/alicepet.log                       │
└───────────────────────────────────────┬──────────────────────────────────────┘
                                        │  按需拉起（关闭即 0 VRAM）
                                        ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│  进程外重 AI 子服务（services/）                                               │
│  • services/ardy/    ARDY Mini Core40 ONNX（20fps 文本生成全身动作 → VMC）     │
│  • services/tts/     Audio2Face-3D Claire（10 维情绪 + 52 ARKit）/ LAM 口型   │
│  • services/motion/  MediaPipe 本地单摄面部/上半身/十指精捕 → VMC              │
│  • services/scene/   Depth Pro 2 PyTorch B 档可选离线高质量重建                │
└──────────────────────────────────────────────────────────────────────────────┘
```

---

## 3. 原生 Swift 主程序 6 层单向模块地图

`AlicePet/Sources/AlicePet/` 当前共 **62 个 Swift 文件（~17.3k 行）**，严格按 `Core/ → Body/ → Spatial/ → Drivers/ → AgentBridge/ → App/` 单向依赖组织，禁止跨层回环或硬编码个人路径：

| 层级 | 目录 | 核心职责与代表模块 |
| :--- | :--- | :--- |
| **L1 · 基础核** | `Core/` | 零 UI/渲染耦合的纯数据与策略层：`AppPaths`（统一路径发现）、`AppLogger`（分类日志）、`ModelProfile`（通用 VRM 外置配置，如 `profiles/alice.json` / `repi.json`）、`FramePacingPolicy`（动态帧率省电：60/30/20/0fps）、`MathAndCamera`、`LightingStyle`、`PhotographyStyle`（预设、16×16 环境拾色、`.cube` 3D LUT 解析） |
| **L2 · 身体层** | `Body/` | 角色姿态、动作混合、表情、情绪与防穿模：`AnimationMixer`（三层解耦混合）、`PoseController`（非对称生理呼吸与站姿重心微晃）、`HierarchicalLookAtController`（瞳孔→头→颈→胸椎反绑对立扭转，背身自动平滑退出）、`SpeechGestureLayer`（说话手臂节拍）、`ArmIKRetargeter`（比例 2-Bone IK）、`AutoColliderBuilder`（复用 `VRMMetalKit` GPU 地板平面碰撞器 + 自动裙摆半径推导）、`VRMAPlaybackController`、`AuthorAnimationPlayer`、`UnityMuscleRetargeter`、`EmotionStateMachine`（8 轴对立情绪惯性）、`ExpressionMixer`、`AssetRecipeStore`、`PropSceneRenderer` |
| **L3 · 空间与特效层** | `Spatial/` | 画中世界建房、导航、立体视差、程序化特效与摄影后期：`CoreMLDepthSceneBuilder`（纯 Swift 调用 `DepthPro2-coreml` ~1.5s 零 Python 建房）、`SceneGeometryBuilder`（二次曲面地板 + 2D 可走网格）、`RoomNavigation`（A* 避障寻路）、`SceneActionController`（自主行走/落座状态机）、`PictureWorldRenderer`（硬件 `depth32Float` 遮挡 + 接触阴影）、`GaussianRoomRenderer`（`SplatIO` 3DGS + 1× MRT 静态烘焙缓存 + 异步 16-bit 基数排序）、`ManekiVFXTypes/Compiler/Renderer`（纯 Swift `maneki-vfx/0` JSON → Metal MSL 编译器与 2D/3D 渲染器）、`PhotographyPostProcessor`（Dual-Kawase Pro-Mist Bloom、深度边缘光、Light Wrap、距离联动 Z-Depth Bokeh、彩条光/炫光、AgX + `.cube` LUT） |
| **L4 · 驱动层** | `Drivers/` | 所有外部输入源与按需子进程驱动：`VMCTrackingController`（内部隔离通道与外部 VMC/OSC 接收）、`HeadParallaxTracker`（原生 `AVFoundation` + `Vision` 20Hz 人脸裸眼 3D 视差，与 MediaPipe 互斥）、`LocalArdyService`、`LocalAudioFaceService`、`LocalMotionService`、`AudioLipSyncTuning`、`ArdyLabPanel` |
| **L5 · Agent 桥** | `AgentBridge/` | 外部大脑/MCP/HTTP 与原生身体的唯一语义边界：`AvatarBodyFacade`（屏蔽 UI 与底层渲染细节，统一执行外观/情绪/动作/房间/识座指令）、`AvatarSceneState`（结构化状态快照）、`LocalControlServer`（基于 Apple `Network.framework` 的零依赖本地 JSON HTTP 服务） |
| **L6 · 应用壳** | `App/` | macOS AppKit 窗口生命周期、菜单与无头工具入口：`main`、`AppDelegate`（状态栏、窗口遮挡/最小化/低电量监听）、`AppMenuBuilder`（极简 4 组原生菜单）、`PetMetalView`、`PetController`（渲染帧循环与子系统编排）、`CLIHeadlessSnapshot`（`--vfx` / `--photo` / `--lut` / `--scene` 离线回归截图）、`CLIServiceTests` |

---

## 4. 核心子系统运行管线

### 4.1 渲染、特效与摄影合成管线（单帧）
1. **动态帧率仲裁（`FramePacingPolicy`）**：窗口完全遮挡或最小化时 `0fps` 暂停渲染；低电量模式 `20fps`；静止挂机 `30fps`；键鼠交互、AI 动作流、行走、3DGS 视差拖拽或摄像头头追时即时切回 `60fps`。
2. **背景与硬件深度（Mode 2）**：
   - 2D 深度模式：渲染背景图并写入 `Depth Pro 2` 深度到 `depth32Float`；
   - 3DGS 立体视差模式：静止 0.18s 后直接复用 1× 非 MSAA MRT 离屏烘焙缓存（**静止零 3DGS 绘制开销**），保留 4× MSAA 清晰角色与硬件深度互遮挡。
3. **VRM 角色与 3D 特效**：4× MSAA 渲染 VRM（MToon 1.0 + GPU SpringBone + `AutoColliderBuilder` 地板平面），同深度缓冲叠加 `ManekiVFXRenderer` 3D 程序化粒子/网格层（天然被桌椅与角色前后遮挡）。
4. **屏幕空间摄影合成（`PhotographyPostProcessor`）**：默认关闭时零离屏显存、零额外 Pass 直出；开启预设后按需分配离屏纹理，依次完成环境色融合、Light Wrap、深度等宽边缘光、距离联动大光圈景深、Pro-Mist 柔光、彩条光/炫光、色调映射与 `.cube` LUT，并保持 Mode 1 透明窗 Premultiplied Alpha 安全。

### 4.2 三层解耦动画与具身自然度（`AnimationMixer`）
- **Layer 0（全身主导源，0.35s SLERP 平滑切换）**：Author Pose / 标准 `.vrma`（`VRMAnimationLoader`）/ ARDY 20fps（+ 比例 2-Bone Arm IK）/ 外部 VMC。
- **Layer 1（程序化叠加微动）**：
  - `PoseController`：非对称生理呼吸波形（联动情绪兴奋/平静轴，相位延迟驱动胸廓 → 双肩 → 双臂）+ 站姿无理数极缓重心微晃；
  - `HierarchicalLookAtController`：瞳孔 → 头（含微歪头）→ 颈 → **胸椎反绑对立扭转（Contrapposto S-Curve）**，二阶弹簧阻尼，`65°–110°` 或镜头转到背后平滑退回正中；ARDY/VRMA 播放时躯干权重自动归零不抢骨，外部 VMC 接管时全权让出；
  - `SpeechGestureLayer`：说话手臂与手腕程序化节拍。
- **Layer 2（面部三轨独立）**：口型（A2F-3D / LAM）/ 上脸表情（`EmotionStateMachine` 8 轴惯性 + 52 ARKit）/ 视线与自然眨眼，互不覆写。

### 4.3 两段式 Markdown 记忆与连续情绪
- **两段式记忆（`soul/`）**：日常交互先以单行时间戳记入 `soul/episodes/YYYY-MM-DD.md`（已由 `.gitignore` 忽略），再由 Heartbeat 周期折叠提炼至 `SOUL.md` / `PROFILE.md` / `MEMORIES.md` / `TODO.md`；人类可读、零数据库依赖。
- **8 轴对立情绪惯性（`EmotionStateMachine`）**：`joy↔sadness`、`affection↔rejection`、`excitement↔calm`、`curiosity↔boredom`、`pride↔embarrassment`、`amusement↔annoyance`、`gratitude↔anger`、`hope↔anxiety`，脉冲抬升并压低对立轴，按半衰期平滑回落至基线，同步驱动表情、A2F-3D 10 维情绪与呼吸节奏。

---

## 5. 本地控制协议（`127.0.0.1:39550`）

由 `LocalControlServer.swift` 暴露，所有语义逻辑收敛在 `AvatarBodyFacade.swift`：

| 方法与路由 | 职责 |
| :--- | :--- |
| `GET /health` | 服务存活与端口健康检查 |
| `GET /state` | 完整 `AvatarSceneState`、情绪轴、当前模式与房间锚点列表 |
| `POST /observe` | 截取当前实时画面 PNG，返回实时图路径、房间原图 `bg.png` 路径与状态摘要（供 VLM 观察） |
| `POST /look` | 设置姿态、手势、表情或注入情绪脉冲 `(emotion, intensity)` |
| `POST /ardy` | 启动、下发实时动作提示词（含 `cfg`）或停止 ARDY 20fps 全身动作 |
| `POST /vrma` | 加载播放或停止标准 `.vrma`（`VRMC_vrm_animation`）动画片段 |
| `POST /scene/load` | 切换指定画中世界房间或 `"empty"` 空透明舞台 |
| `POST /scene/exit` | 退出画中世界回到 Mode 1 桌面透明窗 |
| `POST /scene/walk-sit` | 在房间可走网格上 A* 避障走往指定锚点并自然落座 |
| `POST /scene/stand-up` | 从座位起身恢复站立 |
| `POST /scene/anchors` | 接收 VLM 定位的 2D 归一化坐标 `(u, v)` + 标签 + 朝向，经 `depth.bin` 反投影写入 `scene.json` |

> 即将新增的特效（`/vfx`）与多模态租约/代际取消协议设计，见 [AGENT_ORCHESTRATION.md](AGENT_ORCHESTRATION.md)。
