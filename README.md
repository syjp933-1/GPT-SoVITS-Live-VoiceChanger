<div align="center">

# 🎙️ GPT-SoVITS Live Voice Changer

### 扔进一段 MP3，10 分钟免费炼出「任意人物」实时 AI 变声器
**不用本地配环境 · 不用买显卡 · 不止换音色，连口音、语调、断句与方言味一起克隆！**<br/>
微信 PC 开麦 · 游戏语音整活 · 手机 / 网吧浏览器 0 安装直连 · 支持本地 RTX 30/40/50 离线跑

*Drop a 3–10 min MP3/WAV/MP4 clip into Google Colab → Fine-tune your own real-time AI voice & accent changer in ~10 minutes. Clones timbre, accent & cadence (SenseVoice + GPT-SoVITS v2ProPlus). Works live in WeChat, Discord, Games & any Web Browser with zero local GPU.*

<p>
  <a href="https://colab.research.google.com/github/syjp933-1/cks-gptsovits-voice/blob/main/colab/CKS_GPT_SoVITS_Colab_AllInOne.ipynb">
    <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab" height="24"/>
  </a>
  <a href="https://github.com/syjp933-1/cks-gptsovits-voice/stargazers">
    <img src="https://img.shields.io/github/stars/syjp933-1/cks-gptsovits-voice?style=flat&color=yellow" alt="GitHub Stars" height="24"/>
  </a>
  <img src="https://img.shields.io/badge/TTS-GPT--SoVITS%20v2ProPlus-orange" alt="GPT-SoVITS v2ProPlus" height="24"/>
  <img src="https://img.shields.io/badge/ASR-SenseVoice%20~110ms-brightgreen" alt="SenseVoice ~110ms" height="24"/>
  <img src="https://img.shields.io/badge/Input-MP3%20%2F%20WAV%20%2F%20M4A%20%2F%20MP4-blueviolet" alt="Any Audio Input" height="24"/>
  <img src="https://img.shields.io/badge/GPU-Colab%20%2F%20RTX%2030%2F40%2F50-76B900" alt="GPU Support" height="24"/>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-blue" alt="MIT License" height="24"/>
  </a>
</p>

<p>
  <a href="#-核心亮点为什么比传统-rvc-变声器更炸">⚡ 对比传统变声器</a> ·
  <a href="#-10-分钟零显卡极速上手直接传-mp3">🚀 传 MP3 三步上手</a> ·
  <a href="#-三种开麦玩法手机--微信游戏--本地独显">🎮 微信/游戏开麦</a> ·
  <a href="#-技术架构与实测数据">📊 实测延迟与架构</a> ·
  <a href="docs/WECHAT_AND_GAMING_AUDIO_GUIDE.md">🎧 虚拟麦排坑指南</a>
</p>

</div>

---

## 🔥 一句话看懂它能干嘛

找一段 **3~10 分钟的语音素材（MP3 / WAV / M4A / 甚至 MP4 视频都行）**，直接拖进本项目的一键 **Google Colab 笔记本**：

1. **云端全自动处理**：自动解码 → 可选 **Demucs 一键去背景音乐** → 智能切句与精选 Top-3 黄金参考音 → SenseVoice 自动打标 → **6~10 分钟炼出你的专属声音模型**。
2. **立刻上线公网实时变声**：自动启动流式推理网关 + **Cloudflare 免费 HTTPS 公网隧道**。
3. **你说普通话，对面听到的直接是目标声音与口音**：
   - 📱 **手机 / 网吧浏览器**：打开链接直接说话变声，**0 安装**；
   - 🎮 **Windows 微信 PC / 游戏开麦**：用 `<100 MB` 内存纯 CPU 客户端（还能打成 `<500 KB` 便携包发去网吧），全局按 **`F8`** 或说完停顿 1 秒，**耳机实时监听 + 虚拟麦直出微信 / 游戏 / Discord**！

---

## ⚡ 核心亮点：为什么比传统 RVC 变声器更炸？

用过传统声学变声器（如 RVC / W-Okada）的人都有一个痛点：**它只能改“音色”，改不了“口音和腔调”**——你用普通话喊，变出来只是“像某人声音的普通话”，一听就穿帮。

本项目采用 **`SenseVoiceSmall 极速识别 (~110 ms)` + `微调 GPT-SoVITS v2ProPlus 流式克隆`** 架构，把“炼丹 → 公网穿透 → 双路虚拟麦”整条地狱级排坑链路打通成一键开箱：

| 对比维度 | 传统实时变声器（如 RVC） | 🚀 本项目（SenseVoice + GPT-SoVITS 流式） |
| :--- | :---: | :--- |
| **克隆音色相似度** | ✅ 高 | ✅ **极高（`v2ProPlus` + `ERes2NetV2` 声纹锁定）** |
| **克隆口音 / 方言味 / 断句节奏** | ❌ 不能（保留你自己的口音） | 🔥 **原生全克隆！你说普通话，秒变目标方言腔调与神态** |
| **素材格式与准备** | 需手工切音、去噪、配本地环境 | ⚡ **直接把 MP3 / M4A / MP4 拖进 Colab，可选一键去 BGM** |
| **训练显卡与时间** | 需本地独显折腾半天 | ☁️ **Google Colab GPU（L4/T4），6~10 分钟全自动出炉** |
| **开麦电脑配置要求** | 吃满显卡，开游戏疯狂掉帧 | 💻 **客户端纯 CPU `<100 MB` 内存，0 显卡丝滑开黑** |
| **手机 / 网吧免安装直连** | ❌ 不支持 | 📱 **自带暗黑 Web 控制台 + Cloudflare 公网隧道，打开即说** |
| **微信 PC / 游戏开麦排坑** | 经常回声死循环、蓝牙音质变糊 | 🎧 **内置 WASAPI 双路监听 + 防蓝牙 HFP 降质 + 保姆级排坑指南** |
| **最新 RTX 50 系本地离线部署** | 经常 CUDA / PyTorch 报错 | ✅ **已实测适配 RTX 5060 Blackwell (`sm_120` / cu128) 与 30/40 系** |

> 💡 **极限口音实测案例**：本仓库自带一份完整的极限复现数据报告（[`docs/TRAINING_REPORT.md`](docs/TRAINING_REPORT.md)），用 1945 年 9 分 24 秒历史讲话验证了「标准普通话 → 强特色宁波奉化口音」的迁移效果：在 Colab L4 上 **6~10 分钟**炼成 **290 MB** 权重包，云端跨公网实测 ASR 仅 **`109~122 ms`**，首包出声 **`0.8~1.2 s`**。**你可以将音频替换为任何你拥有合法授权的 MP3 素材（方言、二次元配音、朋友录音、自录干声等）！**

---

## 🚀 10 分钟零显卡极速上手（直接传 MP3！）

**不需要在自己电脑上装 Python、不需要买显卡！** 只要一个浏览器 + 一段 3~10 分钟的音频文件：

### 第 1 步：打开一键 Google Colab 笔记本

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/syjp933-1/cks-gptsovits-voice/blob/main/colab/CKS_GPT_SoVITS_Colab_AllInOne.ipynb)

点击上方按钮后，顶部菜单选择 **`代码执行程序 (Runtime)` → `更改运行时类型` → `GPU`（推荐 L4，免费 T4 亦可）**。

### 第 2 步：依次点运行 Cell 1 → Cell 5（全程约 8~10 分钟）

| 步骤 | 你只需要做什么 | 自动帮你搞定什么 |
| :--- | :--- | :--- |
| **Cell 1** | 点一下运行 | 安装零编译冲突中文轮子环境、下载 `GPT-SoVITS v2ProPlus` 底座与多音字字典、全链路真机自检（若提示 numpy 版本变更，点一次「重新启动会话」后直接从 Cell 2 继续） |
| **Cell 2** | 填个 `VOICE_NAME`，**直接拖进 1 个或多个 `.mp3 / .wav / .m4a / .mp4`** | `ffmpeg` 自动转码 → 若带配乐勾选 `REMOVE_BGM` 自动 **Demucs 分离纯人声** → 32 kHz 智能切句 + 归一化 + 精选 Top-3 黄金参考音频 |
| **Cell 3** | 点一下运行（约 25 秒） | `SenseVoiceSmall` 自动转写全部切片生成训练标注（完全无需手工写字幕） |
| **Cell 4** | 点一下运行（约 5~10 分钟） | 按显存自动配 Batch Size，全自动微调 SoVITS（音色）+ GPT（口音与韵律） |
| **Cell 5** | 点一下运行 | 在线直接试听 3 句克隆效果 + 自动打包下载专属 **`{你的角色}_finetuned_weights.zip`（约 290 MB）** |

### 第 3 步：运行 Cell 6，一键生成公网实时变声地址！

运行 **Cell 6** 后，终端约 20 秒内会打印出：
- **公网 HTTPS 链接**（`https://xxxx.trycloudflare.com`）
- **本次随机安全口令**（一机一密，安全防蹭）

---

## 🎮 三种开麦玩法（手机 / 微信游戏 / 本地独显）

### 方式 A：📱 手机 / 电脑 / 网吧浏览器 0 安装直连（最爽）
直接用任意浏览器打开 Cell 6 打印的 HTTPS 链接 → 粘贴随机口令点 **刷新连接** → 点击 **🎙️ 开启自动说话模式**（或按住说话 / 打字直出），对着麦克风说普通话，立刻变出目标声音与口音！还支持一键下载 WAV 发微信语音。

### 方式 B：🎧 Windows 轻量客户端 + 微信 PC / 游戏开麦（纯 CPU，0 显卡）
想把变声后的声音**实时灌进微信语音、英雄联盟、无畏契约、CS2、Discord、QQ 语音频道**？只需 2 分钟：

1. 下载 [本仓库源码 ZIP](https://github.com/syjp933-1/cks-gptsovits-voice/archive/refs/heads/main.zip) 并解压（或 `git clone`），安装 5 个纯 CPU 轻量依赖：
   ```powershell
   pip install -r requirements_client.txt
   ```
2. 安装官方免费虚拟声卡 [VB-Audio Virtual Cable](https://vb-audio.com/Cable/)。
3. 双击 [`client/launch_client.bat`](client/launch_client.bat) 打开暗黑桌面客户端：
   - **服务地址 & 口令**：粘贴 Colab 打印的地址和口令，点 **🔍 测速/验活**；
   - **🎤 收音麦克风**：选电脑物理麦 / USB 麦（⚠️ 切勿选 `CABLE Output` 或蓝牙 `Hands-Free`）；
   - **🎧 耳机监听**：选你的有线耳机或蓝牙立体声耳机（自动避开蓝牙通话降质）；
   - **🎮 虚拟麦输出**：勾选并选 `CABLE Input (VB-Audio Virtual Cable)`；
   - 点 **▶ 启动音频引擎**，开启 **自动停顿触发** 或在游戏里按住全局 **`F8`** 直接开麦！
   - 🎒 **网吧开黑黑科技**：运行 `python client/build_netbar_portable.py` 可生成 `<500 KB` 的 `AI_Voice_Client_Portable.zip`，直接微信发到网吧电脑解压即连！

👉 **微信收不到音 / 听不到队友 / 蓝牙音质变糊 / 用完恢复电脑声音**：必看保姆级排坑手册 [**`docs/WECHAT_AND_GAMING_AUDIO_GUIDE.md`**](docs/WECHAT_AND_GAMING_AUDIO_GUIDE.md)

### 方式 C：🖥️ 家用 NVIDIA 独显永久本地离线跑（无需一直开 Colab）
把 Cell 5 下载的 `{你的角色}_finetuned_weights.zip` 放到电脑上，两行命令永久本地极速运行（支持 RTX 30/40/50 系，默认安装到 `D:\cks-gptsovits-runtime` 不占 C 盘）：

```powershell
# 1. 一键安装本地 NVIDIA GPU 运行环境（国内网络推荐加 -UseHFMirror）
powershell -ExecutionPolicy Bypass -File server\local_gptsovits_setup.ps1 -UseHFMirror

# 2. 首次启动并自动解压权重（加 --tunnel 可同时公网穿透给异地手机/网吧使用）
D:\cks-gptsovits-runtime\venv\Scripts\python.exe server\local_server.py `
    --weights-zip "你的路径\my_voice_finetuned_weights.zip" `
    --asr sensevoice --port 8765

# 以后直接双击 server\start_local_server.bat 即可秒开
```

---

## 📊 技术架构与实测数据

<details>
<summary><b>📐 展开查看完整系统流式架构图（Mermaid）</b></summary>

```mermaid
flowchart LR
    A["🎤 物理麦克风<br/>(避开蓝牙 HFP 降质)"] --> B["Windows 轻量客户端 / 手机浏览器<br/>(20ms 自适应 VAD / 全局 F8)"]
    B -- "16kHz PCM WAV<br/>HTTPS / LAN" --> C["FastAPI 实时网关<br/>server/gateway_core.py"]
    C --> D["FunASR SenseVoiceSmall<br/>(HuggingFace 极速加载, ~110ms)"]
    D -- "普通话文本" --> E["微调 GPT-SoVITS v2ProPlus<br/>(ERes2NetV2 + T2S GPT + VITS2 流式)"]
    E -- "32kHz 流式音频<br/>+ 可选复古电台 DSP" --> C
    C -- "HTTP Chunked WAV Stream" --> F["DualAudioOutput 双路播放器<br/>(Windows WASAPI)"]
    F --> G["🎧 蓝牙 A2DP / 有线耳机<br/>(本地监听)"]
    F --> H["🔌 VB-Cable Input → CABLE Output<br/>(微信 PC / 游戏 / Discord 麦克风)"]
```

</details>

<details>
<summary><b>📈 展开查看 Colab L4 实测训练超参数与端到端延迟数据</b></summary>

详细复现记录与 10 个 Colab 真实排坑实录见 👉 [`docs/TRAINING_REPORT.md`](docs/TRAINING_REPORT.md)

| 项目 | 实际配置 / 实测结果 |
| :--- | :--- |
| **极限方言参考样本** | 9 分 24 秒纯净单人声 → 自动切片 **79 条** 32 kHz Mono WAV（有效 **506.12 s**，SNR `50~54 dB`） |
| **底座模型** | `RVC-Boss/GPT-SoVITS v2ProPlus`（`chinese-roberta-wwm-ext-large` + `chinese-hubert-base` + `ERes2NetV2`） |
| **微调超参数** | SoVITS: **12 epochs** (`batch_size=8`) / GPT (T2S): **15 epochs** (`batch_size=6`) / FP16 |
| **训练耗时** | Google Colab **NVIDIA L4 (22 GB)** 全流程约 **6~10 分钟**（免费 T4 约 10~15 分钟） |
| **导出权重包大小** | GPT `~148 MB` + SoVITS `~165 MB` + Top-3 参考音频 ≈ **`~290 MB` ZIP** |
| **端到端实测延迟** | Colab L4 + Cloudflare Quick Tunnel：ASR **`109~122 ms`**，首包出声 **`818~1238 ms`**，整句 **`1.30~1.71 s`** |

</details>

<details>
<summary><b>🧰 进阶用法：本地离线切句打包 / 自定义文本底稿对齐 / 复现 1945 奉化口音案例</b></summary>

如果音频很长、想在本地先切好再传一个更小的 `.zip` 到 Colab（或希望提供精确参考文稿做拼音模糊对齐），可使用离线切句器（支持单个 MP3/WAV/FLAC/M4A/MP4 文件，也支持直接传入**包含多个音频的文件夹**）：

```powershell
# 1. 普通自定义声音（直接支持 MP3 / 文件夹，自动跳过 1945 文稿，纯 SenseVoice 标注）
python dataset_prep\prepare_cks_dataset.py --input "你的音频.mp3" --speaker my_voice --out "dataset_prep\out"

# 2. 若有对应的精确逐字稿 .txt，可附加 --transcript 提升强口音/方言对齐精度
python dataset_prep\prepare_cks_dataset.py --input "你的方言素材.mp3" --speaker dialect_demo --transcript "你的逐字稿.txt"

# 3. 复现内置 1945 历史讲话（宁波奉化口音迁移）实验案例
python dataset_prep\prepare_cks_dataset.py --input "你的母带.wav" --speaker cks_1945 --use-1945-demo-transcript
```

执行后会在 `dataset_prep/out/` 生成 `slices/`、`refs/`（Top-3 黄金参考音）与可直接拖入 Colab Cell 2 的 `*_slices_for_colab.zip`。

</details>

<details>
<summary><b>📁 展开查看项目目录结构与零 GPU 离线自动化测试</b></summary>

```text
├── colab/
│   ├── CKS_GPT_SoVITS_Colab_AllInOne.ipynb  # 开箱即用的 6 步 Colab 一键 MP3 炼丹 + 公网开麦 Notebook
│   ├── build_colab_notebook.py              # Notebook 生成脚本（修改请改此文件再重新生成）
│   ├── colab_realtime_gateway.py            # 云端启动 api_v2 + FastAPI 流式网关 + Cloudflared 隧道
│   └── align_cks_transcript.py              # 可选：方言/强口音拼音模糊文本对齐器
├── dataset_prep/
│   ├── prepare_cks_dataset.py               # 通用单文件/文件夹切句器（支持 MP3/WAV/M4A/MP4）+ Top-3 参考音精选
│   └── official_speech_1945.txt             # 可选：1945 历史讲话极限口音实验参考底稿
├── server/
│   ├── gateway_core.py                      # FastAPI 流式网关 + 暗黑 Web 控制台 + SenseVoice/Whisper/Mock ASR
│   ├── dsp_polish.py                        # 可选「复古电台 / 广播质感」零依赖 NumPy/SciPy 实时滤镜
│   ├── local_server.py                      # 本地 NVIDIA GPU（RTX 30/40/50）离线一键启动服务端
│   ├── local_gptsovits_setup.ps1            # Windows 本地 GPU 环境一键安装脚本（默认装 D 盘不占 C 盘）
│   └── start_local_server.bat               # Windows 双击启动本地 GPU 服务端
├── client/
│   ├── cks_voice_client.py                  # Windows 轻量桌面客户端（Tkinter + 20ms VAD + 全局 F8 + 双路输出）
│   ├── audio_io.py                          # Windows WASAPI 探测 + 防蓝牙 HFP 降质 + 双路流式播放引擎
│   ├── vad_engine.py                        # 自适应底噪 20ms VAD 智能断句器
│   ├── build_netbar_portable.py             # 一键打包 <500 KB 网吧/异地便携客户端 ZIP
│   ├── launch_client.bat                    # Windows 双击启动客户端
│   └── install_vbcable_admin.bat            # VB-Cable 虚拟声卡提权安装辅助脚本
├── docs/
│   ├── TRAINING_REPORT.md                   # 完整训练报告、超参数与 10 个 Colab 排坑实录
│   ├── WECHAT_AND_GAMING_AUDIO_GUIDE.md     # 微信 PC / 游戏开麦 / 蓝牙避坑 / 恢复系统默认声音指南
│   └── PUBLISH_TO_GITHUB.md                 # 发布检查清单与运营指南
└── tests/                                   # 离线全链路自动化测试套件（pytest，无需 GPU）
```

无需 GPU 即可在本地运行全链路自动化测试，或启动 `--mock` 模式体验浏览器控制台：

```powershell
pip install -r requirements_client.txt
pip install fastapi uvicorn python-multipart pyyaml httpx pytest pypinyin
python -m pytest -v

# 启动离线模拟服务，浏览器打开 http://127.0.0.1:8765 体验界面与请求链路
python server/local_server.py --mock --runtime-root runtime
```

</details>

<details>
<summary><b>❓ 常见问题速查（FAQ）</b></summary>

| 现象 | 原因 | 解决方法 |
| :--- | :--- | :--- |
| Colab Cell 3 报 `numpy.dtype size changed` | Colab 内核启动时预载了 `numpy 2.x` | 点一次 **代码执行程序 → 重新启动会话**（切勿删除运行时），直接从 **Cell 2 / Cell 3** 继续 |
| 上传的 MP3 带背景音乐，训练出来有杂音 | 训练素材混入了 BGM 或多人说话 | 在 Colab Cell 2 勾选 **`REMOVE_BGM = True`** 自动用 Demucs 提取纯人声，并确保为单人声 |
| 识别日志刷屏「我。」「嗯。」且循环回声 | 客户端 **收音麦克风** 误选成了 `CABLE Output` | 点 **🔄 刷新设备**，确保收音麦选物理麦克风，切勿选 `CABLE Output` |
| 微信语音发出去没声音，但耳机能听到 | `CABLE Output` 被静音或微信吃了 Windows「默认通讯设备」 | 详见 [`docs/WECHAT_AND_GAMING_AUDIO_GUIDE.md`](docs/WECHAT_AND_GAMING_AUDIO_GUIDE.md) |
| 微信里对方听得到我，但我听不到对方 | 音量合成器里微信被静音，或默认通讯输出被切成了 `CABLE Input` | 系统声音 → 音量合成器恢复微信音量，并将耳机设为默认输出 + 默认通讯输出 |
| Colab 重跑 Cell 6 报 `Error 1033` / 端口占用 | 上一次网关进程残留 | Cell 6 已内置 `pkill -9` 自动清理，重新运行 Cell 6 并复制新链接即可 |

</details>

---

## 🗺️ Roadmap（欢迎 ⭐ Star 催更 & PR！）

- [x] **Colab 网页直传单个或多个 MP3 / WAV / M4A / MP4**（零本地 Python 环境）
- [x] **可选 Demucs 一键去背景音乐** + 自动切句 + Top-3 黄金参考音频筛选
- [x] **SenseVoiceSmall + GPT-SoVITS v2ProPlus** 全链路实时变声与口音克隆
- [x] **手机 / 网吧浏览器 0 安装直连** + Windows 双路 WASAPI 客户端 + 微信/游戏开麦
- [x] **本地 NVIDIA RTX 30 / 40 / 50 (`sm_120`)** 一键离线部署
- [ ] 🔥 **多角色音色热切换**：在桌面端和网页端一键秒切不同克隆声音
- [ ] 🔥 **免安装 Windows `.exe` 客户端**：GitHub Releases 直接下载双击运行
- [ ] 🔥 **英 / 日 / 粤多语种混合实时变声**与更低首包流式延迟优化

---

## 🙏 致谢与上游开源项目

- [RVC-Boss/GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) — 核心少样本语音克隆与 `v2ProPlus` 流式 TTS 架构
- [FunAudioLLM/SenseVoice](https://github.com/FunAudioLLM/SenseVoice) & [modelscope/FunASR](https://github.com/modelscope/FunASR) — 超低延迟语音识别
- [facebookresearch/demucs](https://github.com/facebookresearch/demucs) — 可选高精度人声/背景音乐分离
- [Cloudflare Tunnel (`cloudflared`)](https://github.com/cloudflare/cloudflared) & [VB-Audio Virtual Cable](https://vb-audio.com/Cable/)

---

## ⭐ Star History

如果这个项目让你玩得开心或帮你少踩了三天环境坑，欢迎点一个右上角的 **⭐ Star** 支持一下！你的 Star 是持续更新「多角色热切换 + 免安装 EXE 版」的最大动力。

<a href="https://star-history.com/#syjp933-1/cks-gptsovits-voice&Date">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=syjp933-1/cks-gptsovits-voice&type=Date&theme=dark" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=syjp933-1/cks-gptsovits-voice&type=Date" />
   <img alt="Star History Chart" src="https://api.star-history.com/svg?repos=syjp933-1/cks-gptsovits-voice&type=Date" />
 </picture>
</a>

---

## ⚖️ 开源协议与合理使用声明

- 本项目代码采用 [MIT License](LICENSE) 开源。仓库仅包含源码、训练笔记本、文档与示例校对稿，**不包含任何原始录音、参考音频、微调模型权重及第三方安装程序**。
- 请仅在获得合法授权的范围内使用音频素材，对外展示或语音通话时向听众明确说明声音由 AI 合成；严禁用于冒充他人身份、欺骗诈骗、诽谤造谣或侵犯声音权/著作权等违法违规用途。使用远端推理服务时，麦克风音频将发送至所填写的服务器地址。
