# SoVITS TTS — Android 本地离线 NPU 语音合成引擎 & 一键导出工具

> **项目声明**：本项目基于开源项目 **[GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS)**（适配 `v2Pro` / `v2ProPlus` 版本）二次开发，旨在将你在电脑上训练好的 GPT-SoVITS 角色模型，零门槛一键转换为 **Android 全本地离线、高通骁龙 Hexagon HTP NPU 流式加速** 的系统级 TTS 语音引擎。
>
> **纯净独立仓库说明**：本仓库**不包含**任何 GPT-SoVITS 原项目源码、Python 运行环境（`runtime/`）、预训练底模或角色权重。使用时只需将本项目复制到你本地的 **GPT-SoVITS v2Pro 目录下**，即可直接复用原项目整合包环境一键启动！

---

## 核心特性

- **零基础 PC 导出网页**：双击 `.bat` 在浏览器中下拉选择 `.ckpt` / `.pth`，自动识别 `v2Pro` / `v2ProPlus`、内置 Whisper/Paraformer 自动识别参考音频文本、自动打包为单个 `<角色名>_npu.zip`。
- **一键去口音 + 去句尾沙哑增强**：内置全自动增强流水线（全频段纯录音室底模融合 + 句尾谐噪比 HNR 门控双语零 BERT 微调），轻松消除日语模型跨语种读中文时的「大佐口音」与句尾低降调干涩气泡音，并提供增强前后 A/B 对比试听。
- **手机端免数据线 / 免 ADB 直接导入 `.zip`**：在 **SoVITS TTS** App 内直接点击 **「📦 导入模型包 (.zip)」**，选中从局域网浏览器、微信/QQ 或文件传输过来的 `*_npu.zip` 即可自动校验解压加载，无需开启 USB 调试。
- **跨代骁龙 NPU 硬件加速 + 全机型兜底**：
  - 高通骁龙旗舰/次旗舰（骁龙 7+ Gen 2 / 8 Gen 2 / 8 Gen 3 / 8 Elite 及以上）：HiFi-GAN 声码器 100% 卸载至 **Hexagon HTP NPU**（首次在手机本地自动编译专属 `.ctx.onnx` 缓存），配合 ARMv9 INT8 自回归解码与句内流式分包，实测首包延迟（TTFA）可低至 **`200–650 ms`**，长篇听书发热极低。
  - 天玑 / 麒麟 / 旧骁龙等其他芯片：无需更换模型包，App 自动回退至多核 XNNPACK CPU 流式推理。
- **系统级 Android TTS 服务**：内置离线日/中/英三语 G2P 词典，可直接作为 Android 系统首选 TTS 引擎，无缝接入 **Legado（阅读）**、多看、静读天下等任意第三方阅读器，支持息屏后台稳定朗读（已集成 `WAKE_LOCK`）。

---

## 目录结构

```text
SoVITS-TTS/
├── README.md                              # 本文档
├── 一键启动_SoVITS-TTS导出工具.bat          # 【小白入口】双击启动浏览器导出网页
├── sovits_tts_tools/                      # PC 端全自动工具脚本（无原 GPT-SoVITS 代码）
│   ├── webui_mobile.py                    # Gradio 中文 WebUI（含局域网手机下载页）
│   ├── export_onnx_npu.py                 # 通用一键 ONNX-NPU 导出、W8A16 校准与 ZIP 打包核心
│   ├── enhance_bilingual.py               # 通用一键去口音 + 去句尾沙哑全自动增强流水线
│   ├── common.py                          # 自动目录定位、版本校验、ASR 识别、全频段融合与 ADB 工具
│   └── build_g2p_assets.py                # Android 端内置离线日/中/英 G2P 词典构建脚本
├── mobile_release/                        # 手机端预编译成品与可选 ADB 工具
│   ├── SoVITS-TTS.apk                     # 最新预编译 Android 安装包 (v4.1 QNN HTP NPU + ZIP 导入)
│   ├── deploy_adb.bat                     # （可选）USB/无线 ADB 一键装 APK 并推模型
│   ├── install_model_adb.bat              # （可选）拖拽单个 onnx_npu 文件夹推送至手机
│   └── adb/                               # Windows 自包含 ADB 工具
└── android/                               # 纯净 Android App 源码工程（可直接用 Android Studio 打开）
```

---

## 快速开始（零基础 3 步上手）

### 第 1 步：复制到 GPT-SoVITS 目录
1. 提前准备好官方 **GPT-SoVITS v2Pro 整合包**（包含 `GPT_SoVITS/`、`runtime/` 与 `GPT_SoVITS/pretrained_models/`），并在原版 WebUI 中训练好 `v2Pro` 或 `v2ProPlus` 模型（也可以直接使用别人分享的 `v2Pro` / `v2ProPlus` `.ckpt` + `.pth` 权重）。
2. 将整个 **`SoVITS-TTS` 文件夹**直接复制到你的 **GPT-SoVITS 主目录下**（两种放法均可自动识别）：
   - **推荐放法（不弄乱原目录）**：放到 `<你的GPT-SoVITS目录>\SoVITS-TTS\`
   - **平铺放法**：直接把本文件夹里的内容复制到 `<你的GPT-SoVITS目录>\`

### 第 2 步：双击一键转换模型
1. 双击运行 **`一键启动_SoVITS-TTS导出工具.bat`**，脚本会自动调用 GPT-SoVITS 内置的 `runtime\python.exe` 并在浏览器打开中文操作页面（默认端口 `9888`）。
2. 在网页中完成 3 项选择：
   - **① 选模型**：在下拉框选择你的 `GPT (.ckpt)` 与 `SoVITS (.pth)` 权重，并填写手机端显示的角色名称。
   - **② 选参考音频**：拖入一段 3–10 秒干净单人参考音频，点击 **「🎙️ 自动识别参考文本」** 自动填入文本并核对。
   - **③ 选模式并转换**：
     - **`✨ 轻量防句尾沙哑融合 + 转 NPU`（推荐快速体验，约 1 分钟，CPU/GPU 均可）**：自动融合 25% 多语种底模并恢复中文声调嵌入，无需训练即可显著缓解高频动漫声线低音干涩，直接生成手机模型包。
     - **`⚡ 快速直转 NPU`（约 1 分钟）**：纯中文模型或只需要原语种朗读时直接无损导出。
     - **`🔥 一键去口音 + 去句尾沙哑全自动增强 + 转 NPU`（推荐日语角色读中文小说，需 N 卡 ≥6GB 显存，约 8–12 分钟）**：全自动生成 HNR 门控纯净中文语料并完成零 BERT 双语微调（有原训练 `logs/` 自动复用真实原声，仅有 `.ckpt/.pth` 时自动生成日语保底语料），提供增强前后试听对比并自动导出 NPU 模型包。
3. 转换完成后，网页右侧可直接试听中/日流式效果，并生成手机导入包 **`<角色名>_npu.zip`**（位于 `<GPT-SoVITS目录>\android_models\<角色名>\<角色名>_npu.zip`）。

### 第 3 步：安装 App 并免线导入模型到手机
- **方式 A：免数据线 / 免 USB 调试（推荐）**
  1. 确保手机与电脑连在同一个 Wi-Fi，用手机浏览器打开网页顶部提示的局域网地址（如 `http://192.168.x.x:9888`），切换到 **「📱 手机下载 APK / 模型包」** 标签页。
  2. 直接点击下载并安装 **`SoVITS-TTS.apk`**，再下载刚导出的 **`<角色名>_npu.zip`**（也可以把 APK 和 `.zip` 通过微信/QQ/数据线传到手机）。
  3. 打开手机上的 **`SoVITS TTS`** → 点击绿色按钮 **「📦 导入模型包 (.zip)」** → 选择刚下载的 `.zip` 文件，App 会自动校验、解压并加载（骁龙手机首次加载会自动编译 NPU 缓存，耗时约 15–30 秒，之后秒开）。
  4. 点击 App 底部 **「⚙️ 打开系统文本转语音 (TTS) 设置」**，将系统首选引擎设为 **`SoVITS TTS`**，即可在任意听书/阅读软件中全离线朗读。
- **方式 B：USB / 无线 ADB 一键直推（极客可选）**
  - 手机开启 USB 调试连上电脑，可直接在网页中点击 ADB 安装/推送按钮，或双击 `mobile_release\deploy_adb.bat`。

---

## 进阶：命令行一键调用（脚本自动化）

在 GPT-SoVITS 目录下使用内置 `runtime\python.exe` 运行：

```bat
REM 任意 v2Pro / v2ProPlus 模型一键转 NPU + 轻量防沙哑融合 + 生成手机导入 ZIP
runtime\python.exe SoVITS-TTS\sovits_tts_tools\export_onnx_npu.py ^
    --name my_char ^
    --gpt GPT_weights_v2Pro/my_char-e8.ckpt ^
    --sovits SoVITS_weights_v2Pro/my_char_e8_s200.pth ^
    --ref-audio path\to\ref.wav ^
    --ref-text "与参考音频完全一致的文本。" ^
    --lang ja ^
    --blend-base 0.25

REM 附带 --push 可在导出后直接通过 ADB 推送到已连接的手机并自动清理旧 NPU 缓存
```

---

## 自行编译 Android APK（开发者）

`android/` 目录是完整纯净的 Gradle 工程（仅支持 `arm64-v8a`，集成 ONNX Runtime Mobile QNN `1.29.0` 与高通 QNN Runtime `2.42.0`）：

```bat
cd android
gradlew.bat assembleDebug
```

编译产物位于 `android\app\build\outputs\apk\debug\app-debug.apk`。

> **注**：当前 APK 为保持与早期测试机已部署模型目录兼容，内部包名仍沿用 `com.example.simpletts`，桌面与系统 TTS 引擎显示名称已统一为 **`SoVITS TTS`**。

---

## 致谢

- 核心声学与语言模型架构基于 **[RVC-Boss/GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS)**（`v2Pro` / `v2ProPlus`）。
- 端侧推理与 NPU 加速基于 **ONNX Runtime Mobile** 与 **Qualcomm QNN SDK (Hexagon HTP)**。
