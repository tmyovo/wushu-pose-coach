# Wushu Pose Coach（武术场地多人实时动作纠偏 · 100% 离线 Android 应用）

完全离线运行的原生 Android（Kotlin）多人姿态识别与动作纠偏系统，面向**武术训练场、刺杀操、棍术、长枪及徒手集体操练**场景：支持用户自行录制或导入任意标准示范视频生成本地 JSON 动作模板，在 4～20 人同框时实时追踪每位学员姿态，一旦动作不标准立即以**红框 + 红色错误肢体连线 + 文字问题提示**高亮纠偏。

---

## 一、核心技术栈评估与选型说明

结合实测场地视频特征（单人持步枪刺刀教学 + 户外 15+ 人迷彩方阵持短刺刀远景操练），我们对原需求技术栈做了系统评估并进行了关键工程优化：

| 模块 | 原提案 | 最终采用方案 | 优化理由 |
| --- | --- | --- | --- |
| **应用框架** | Kotlin + CameraX + 原生 Canvas Overlay | **保留并强化**：Kotlin + CameraX (`1.4.1`) + Media3 ExoPlayer (`1.5.1`) + 自定义 `OverlayView` | 端侧零拷贝帧流与低延迟 Canvas 绘制最佳选择；新增 Media3 `TextureView` 实现练习视频导入回放与画面逐帧精准对齐 |
| **多人姿态推理** | YOLOv8n-pose / YOLO11n-pose (TFLite 或 ONNX) | **ONNX Runtime Android (`1.22.0`) + YOLO11n-pose (`480×480` 默认，动态兼容 `320/416/480/640`)** | 相比 TFLite，Ultralytics 导出 `.onnx` 无图算子转换坑；单次前向即可输出任意人数检测框 + 17 关键点；默认启用 **XNNPACK**（全机型稳定加速），并自动读取模型输入尺寸，兼顾 **YOLO11n-pose 与 YOLOv8n-pose** |
| **推理输入分辨率** | 320×320 或 416×416 | **默认 480×480（CI 可一键切换 320/416/480/640）** | 广角远景多人方阵（如 10～20 人）在 320 分辨率下后排人物像素偏小，480 在流畅度与远景关键点精度间取得最佳平衡 |
| **持械角度检测** | OpenCV Android SDK | **零依赖纯 Kotlin 混合器械估计器 (`WeaponAxisEstimator`)** | 省去 40～60MB OpenCV 原生库体积与 ABI 兼容负担：**双手长械（刺杀枪/棍/长枪）** 采用双腕主轴向量 + 垂直梯度校验；**单手持械（短刺刀/刀剑）** 采用手腕延伸扇区梯度射线投票；遮挡/模糊时自动降级为仅比对人体姿态 |
| **多人 ID 追踪** | IoU / 简易 ByteTrack | **ByteTrack-lite（常速预测 + 高/低置信度两阶段匹配 + IoU/中心距融合 + 14 帧丢失保护）** | 弓步突刺、转身、短暂遮挡时 `P1 / P2 / P3...` 编号保持稳定不跳变 |
| **动作比对与防抖** | 简化 DTW + 滤波防抖 | **One-Euro 自适应滤波 + 滑窗子序列 DTW + 滞回防抖与标签冷却** | 允许不同学员动作快慢差异与错峰起步；静止平滑无抖动、爆发动作无拖影；单帧关键点抖动绝不触发红框闪烁；遮挡关键点自动跳过判定 |

---

## 二、核心功能一览

1. **模式一：实时检测 (`LiveDetectFragment`)**
   - **实时摄像头多人检测**：支持前后镜头一键切换，CameraX `OUTPUT_IMAGE_FORMAT_RGBA_8888` 异步单线程推理，避免帧堆积。
   - **导入练习视频检测**：支持直接从相册导入训练视频（如团体操练录像）回放检测，支持暂停逐帧查看、拖动进度条、`0.5x / 1.0x` 变速播放。
   - **视觉警示（绿正常 / 红框 + 红线 + 红点预警）**：
     - 动作标准：半透明绿色检测框 + 绿色骨骼线 + 匹配度百分比 (`P1 · 93%`)。
     - 动作偏差：加粗红色外框 + 顶部醒目问题胶囊（如 `P2: 左肘过弯`、`P4: 重心偏高`、`P1: 持械指向偏移`）+ 具体出错部位的骨骼连线与关节点高亮标红，其余正确部位保持低调灰绿色。
   - **轻量悬浮控制栏**：切换动作模板、实时拖动**动作容差阈值**滑块（`0.5x 严格` ~ `1.8x 宽松`）、一键开关骨骼线 / 文字提示 / 器械轴线 / 镜像兼容、导入自定义 `.onnx` 模型。

2. **模式二：录制标准动作 (`RecordTemplateFragment`)**
   - 支持直接调用 CameraX 录制标准示范视频，或从手机相册导入任意教学视频。
   - 提供双滑块起止时间裁剪 (`RangeSlider`) + 实时预览帧，可命名保存、选择器械模式（徒手 / 单手持械 / 双手长械）和抽帧采样率（6/8/12 fps）。
   - 离线解析时自动锁定画面前景核心示范者（自动过滤背景路人/陪练），生成轻量本地 **JSON 动作模板**。

3. **模式三：模板管理 (`TemplateManagerFragment`)**
   - 内置 3 个开箱即用示例模板（`刺刀突刺`、`棍棒平扫`、`通用弓步冲拳`）。
   - 支持一键设为当前检测模板、查看关节角度范围摘要与 JSON 原文、重命名、导入/导出分享 JSON 文件、删除。

---

## 三、项目目录结构

```text
wushu-pose-coach/
├── .github/workflows/build-apk.yml          # GitHub Actions 云端自动导出模型、单测并构建 APK
├── scripts/export_yolo_pose_onnx.py         # 可复现的 YOLO11n-pose / YOLOv8n-pose -> ONNX 导出校验脚本
├── app/
│   ├── build.gradle.kts
│   └── src/
│       ├── main/
│       │   ├── AndroidManifest.xml
│       │   ├── assets/
│       │   │   ├── models/README_MODELS.txt # 模型放置说明（CI 自动打包 yolo11n-pose.onnx）
│       │   │   └── templates/               # 内置 3 份标准动作 JSON 示例模板
│       │   └── java/com/wushupose/coach/
│       │       ├── MainActivity.kt
│       │       ├── model/                   # 17 关键点、动作模板 JSON、评估状态模型
│       │       ├── inference/               # YoloPoseDetector / YoloPoseOutputParser / WeaponAxisEstimator / ImageUtils
│       │       ├── tracking/                # MultiPersonTracker (ByteTrack-lite)
│       │       ├── pose/                    # OneEuroFilter / PoseFeatureExtractor / SubsequenceDtwMatcher / ActionEvaluator
│       │       ├── template/                # TemplateRepository / VideoTemplateBuilder
│       │       └── ui/                      # OverlayView / LiveDetectFragment / RecordTemplateFragment / TemplateManagerFragment
│       └── test/java/com/wushupose/coach/   # JVM 单元测试（推理输出解码、器械估计、追踪、DTW、防抖、JSON编解码）
└── README.md
```

---

## 四、免本地环境：GitHub Actions 一键云端编译 APK

本地**无需安装 Android Studio 或 JDK**，按以下步骤推送代码到 GitHub 即可自动产出可直接安装的离线 Debug APK：

### 1. 推送代码到你的 GitHub 仓库（推荐仓库名：`wushu-pose-coach`）

先在 GitHub 创建空仓库 `wushu-pose-coach`（`git@github.com:tmyovo/wushu-pose-coach.git`），然后在项目目录执行：

```bash
cd wushu-pose-coach
git init
git branch -M main
git add .
git commit -m "feat: initial offline multi-person wushu pose coach Android app"
git remote add origin git@github.com:tmyovo/wushu-pose-coach.git
git push -u origin main
```

### 2. 自动编译与下载 APK

1. 打开 GitHub 仓库页面的 **Actions** 标签页，等待 **`Build Offline Android APK`** 工作流自动运行完成（首次约 3～5 分钟，含自动导出并打包 `yolo11n-pose.onnx` 离线模型 + 运行全部单元测试 + 编译 APK）。
2. 构建成功后，点击本次运行记录底部的 **Artifacts -> `wushu-pose-coach-debug-apk`** 即可下载压缩包，解压后将 `.apk` 传输到 Android 8.0+ 手机安装即可完全离线使用。
3. 你也可以在 Actions 页面点击 **Run workflow** 手动触发编译，并自由选择：
   - `model_name`：`yolo11n-pose`（推荐）或 `yolov8n-pose`
   - `imgsz`：`480`（默认均衡）/ `640`（远景多人更清晰）/ `416` / `320`（低端机极速）
   - `bundle_model`：`true`（自动内置离线模型，开箱即用）或 `false`（仅打包轻量空壳 APK，后续在手机端手动导入 `.onnx`）

---

## 五、离线模型手动获取方式（可选）

如果选择不通过 CI 内置模型，或想自行替换成 `640×640` / 自定义微调的 YOLO-Pose 模型：

1. 在任意有 Python 环境的机器运行：
   ```bash
   pip install ultralytics onnx onnxruntime
   python scripts/export_yolo_pose_onnx.py --model yolo11n-pose --imgsz 480 \
       --output app/src/main/assets/models/yolo11n-pose.onnx
   ```
2. **方式 A（打包进 APK）**：将 `.onnx` 放入 `app/src/main/assets/models/yolo11n-pose.onnx` 后编译。
3. **方式 B（免重新编译）**：直接将 `.onnx` 发送到手机，在 App「实时检测」界面点击 **「导入模型」** 选择该文件即可立即生效。未放模型时 App 会友好提示，绝不闪退。

---

## 六、训练场实拍使用建议

- **机位建议**：手机横屏或竖屏固定在三脚架上，镜头尽量与示范视频拍摄视角一致（正面/斜 45°/侧面）；若镜头与示范左右方向相反，开启悬浮栏中的 **「镜像兼容」** 即可。
- **远景多人群体（10～20 人）**：建议在 GitHub Actions 中使用 `imgsz=640` 构建 APK，后排人物的关键点稳定度会显著提升。
- **自定义标准动作**：先用「录制标准动作」录入教官单人完整示范动作（或直接导入教学视频并裁剪出单招起止时间），保存后立即在训练场或导入团体操练视频进行多人实时纠偏。
