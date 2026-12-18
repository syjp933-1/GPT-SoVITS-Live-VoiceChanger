# CKS Voice · 中文准实时语音转换

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/syjp933-1/cks-gptsovits-voice/blob/main/colab/CKS_GPT_SoVITS_Colab_AllInOne.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![GPT-SoVITS v2ProPlus](https://img.shields.io/badge/TTS-GPT--SoVITS%20v2ProPlus-orange.svg)](https://github.com/RVC-Boss/GPT-SoVITS)
[![ASR SenseVoiceSmall](https://img.shields.io/badge/ASR-FunASR%20SenseVoiceSmall-green.svg)](https://github.com/FunAudioLLM/SenseVoice)

对着麦克风说一句普通话，停顿约一秒或松开 `F8`。SenseVoiceSmall 先把语音转成文字，微调后的 GPT-SoVITS v2ProPlus 再按目标音色和韵律合成语音。Windows 客户端可以同时把结果送到耳机和虚拟麦克风，也可以直接在浏览器里试听。

项目以蒋介石 1945 年的历史讲话为研究案例，探索普通话向宁波奉化口音的迁移。**仓库包含源码、训练笔记本、实验记录和校对文本。原始录音、训练切片、参考音频、模型权重和第三方安装器均未随仓库发布。** 要合成目标声音，需要自行准备有权使用的素材与模型。

| 你想做什么 | 从这里开始 |
| --- | --- |
| 不下载模型，检查语音请求和播放链路 | [离线测试](#offline-tests) |
| 用自己的录音训练模型 | [准备数据](#prepare-data) · [打开 Colab](https://colab.research.google.com/github/syjp933-1/cks-gptsovits-voice/blob/main/colab/CKS_GPT_SoVITS_Colab_AllInOne.ipynb) |
| 连接现有服务，设置耳机与虚拟麦克风 | [客户端连接](#connect) · [音频路由指南](docs/WECHAT_AND_GAMING_AUDIO_GUIDE.md) |
| 了解训练参数、延迟和环境问题 | [训练报告](docs/TRAINING_REPORT.md) |

> 请在取得授权的范围内使用录音，向听众说明声音由 AI 合成。不要将合成语音冒充历史原声或本人实时发言，或用于欺骗、诈骗和侵权。连接远端服务时，录音会发送到所填的服务器。

## 为什么要先转成文字？

直接变声通常会保留说话者的断句和发音。这里先识别说了什么，再由语音合成模型生成发音和节奏，适合研究目标口音。代价是需要等一句话结束，识别错误也会带到合成结果中。训练报告记录了特定设备下的延迟，口音相似度尚未经过独立盲测。

## 🏗️ 系统架构

```mermaid
flowchart LR
    A["🎤 物理麦克风<br/>(避开蓝牙 HFP 降质)"] --> B["Windows 轻量客户端 / 浏览器<br/>(20ms 能量+过零率 VAD / 全局 F8)"]
    B -- "16kHz PCM WAV<br/>HTTPS / LAN" --> C["FastAPI 实时网关<br/>server/gateway_core.py"]
    C --> D["FunASR SenseVoiceSmall<br/>(HuggingFace 极速加载, ~110ms)"]
    D -- "普通话文本" --> E["微调 GPT-SoVITS v2ProPlus<br/>(ERes2NetV2 + T2S GPT + VITS2 流式)"]
    E -- "32kHz 流式音频<br/>+ 可选 1945 老广播 DSP" --> C
    C -- "HTTP Chunked WAV Stream" --> F["DualAudioOutput 双路播放器<br/>(Windows WASAPI)"]
    F --> G["🎧 蓝牙 A2DP / 有线耳机<br/>(本地监听)"]
    F --> H["🔌 VB-Cable Input → CABLE Output<br/>(微信 PC / 游戏语音输入)"]
```

---

## 📊 训练参数与实测数据速览

详细复现记录见 👉 [**完整训练报告与排坑日志 `docs/TRAINING_REPORT.md`**](docs/TRAINING_REPORT.md)

| 项目 | 实际配置 / 实测结果 |
| :--- | :--- |
| **原始纯净人声母带** | 9 分 24 秒（`563.82 s`），44.1 kHz Mono 24-bit 无配乐纯人声（1945 历史讲话） |
| **自动切片后训练集** | **79 条** 32 kHz Mono 16-bit PCM WAV，总有效时长 **506.12 秒**（最短 `3.40 s` / 中位 `6.60 s` / 最长 `8.58 s`，估计信噪比 `50~54 dB`，峰值 `-1.51 dBFS`） |
| **文本标注与校对** | `FunASR SenseVoiceSmall` 自动转写 + [`colab/align_cks_transcript.py`](colab/align_cks_transcript.py) 拼音/字符模糊对齐 `dataset_prep/official_speech_1945.txt` |
| **底座模型版本** | `RVC-Boss/GPT-SoVITS` **`v2ProPlus`**（含 `chinese-roberta-wwm-ext-large` + `chinese-hubert-base` + `ERes2NetV2` 说话人声纹模块） |
| **训练硬件与耗时** | Google Colab **NVIDIA L4 (22.0 GB VRAM)**，全流程（特征提取 + SoVITS + GPT）约 **6~10 分钟** |
| **微调超参数** | SoVITS: **12 epochs** (`batch_size=8`, 252 steps) / GPT (T2S): **15 epochs** (`batch_size=6`) / FP16 |
| **导出权重大小** | GPT `cks_1945-e15.ckpt` (**148.12 MB**) + SoVITS `cks_1945_e12_s252.pth` (**164.76 MB**) + 3 条精选参考音频 ≈ **290.22 MB** ZIP |
| **端到端实测延迟** | Colab L4 + Cloudflare Quick Tunnel：ASR **`109~122 ms`**，首包出声 **`818~1238 ms`**，整句总耗时 **`1.30~1.71 s`** |

---

## 📁 目录结构

```text
cks-gptsovits-voice/
├── dataset_prep/
│   ├── prepare_cks_dataset.py           # 离线智能切句 + 归一化 + 精选 Top-3 参考音频 + 打包 Colab 上传包
│   └── official_speech_1945.txt         # 1945 讲话校对参考文稿（用于拼音/文本模糊对齐纠偏）
├── colab/
│   ├── build_colab_notebook.py          # Colab Notebook 生成器（修改请改此文件再重新生成）
│   ├── CKS_GPT_SoVITS_Colab_AllInOne.ipynb # 开箱即用的 6 步 Google Colab 一键训练与公网推理 Notebook
│   ├── align_cks_transcript.py          # ASR 转写与历史文稿的拼音模糊对齐器
│   └── colab_realtime_gateway.py        # 云端启动 GPT-SoVITS api_v2 + FastAPI 网关 + Cloudflared 隧道
├── server/
│   ├── gateway_core.py                  # FastAPI 流式网关 + 内置移动端/网吧 Web UI + SenseVoice/Whisper/Mock ASR
│   ├── dsp_polish.py                    # 可选「1945 老式电台/广播质感」零依赖 NumPy/SciPy 润色器
│   ├── local_server.py                  # 本地 NVIDIA GPU（RTX 30/40/50）一键启动服务端 + 可选公网穿透
│   ├── local_gptsovits_setup.ps1        # Windows 本地 GPU 运行环境一键安装脚本（默认安装到 D 盘不占 C 盘）
│   └── start_local_server.bat           # Windows 双击启动本地 GPU 服务端
├── client/
│   ├── cks_voice_client.py              # 轻量 Windows 桌面客户端（Tkinter + VAD + 全局 F8 + 双路输出）
│   ├── audio_io.py                      # Windows WASAPI 音频设备探测 + 防蓝牙 HFP 降质 + 双路流式播放引擎
│   ├── vad_engine.py                    # 20ms 帧长自适应底噪 VAD 断句器
│   ├── build_netbar_portable.py         # 打包 <500 KB 轻量便携客户端 ZIP（可通过聊天软件直接发去网吧）
│   ├── launch_client.bat                # Windows 双击启动客户端
│   ├── install_vbcable_admin.bat        # VB-Cable 虚拟声卡提权安装辅助脚本
│   └── client_settings.example.json     # 客户端配置模板
├── docs/
│   ├── TRAINING_REPORT.md               # 完整训练报告、超参数说明与 Colab 排坑实录
│   ├── WECHAT_AND_GAMING_AUDIO_GUIDE.md # 微信 PC / 游戏开麦 / 蓝牙耳机避坑 / 恢复电脑默认音频指南
│   └── PUBLISH_TO_GITHUB.md             # 源码发布前检查清单
├── tests/                               # 离线全链路自动化测试套件（pytest）
├── requirements_client.txt              # 轻量桌面客户端依赖（纯 CPU，仅 5 个包）
├── requirements_server.txt              # 推理网关与服务端依赖
├── CONTRIBUTING.md
└── LICENSE                              # MIT License
```

---

## 🛠️ 环境要求

### 1. 仅使用轻量桌面客户端（连云端 Colab 或局域网/公网服务端）
- **系统**：Windows 10 / 11（64-bit）
- **显卡**：**不需要独立显卡**（纯 CPU，内存占用 < 100 MB）
- **Python**：Python 3.10+（仅需 5 个包：`numpy`、`scipy`、`sounddevice`、`soundfile`、`requests`）
- **虚拟麦（微信/游戏开麦必需）**：官方免费 [VB-Cable Virtual Audio Device](https://vb-audio.com/Cable/)

### 2. 云端训练与推理（最省心，推荐）
- **平台**：Google Colab（免费 T4 15 GB / 付费 L4 22 GB / A100 40 GB 均可；强烈推荐 **L4**，原实验训练耗时约 6~10 分钟，实际随环境变化）
- **本地无需任何 GPU**

### 3. 本地 Windows GPU 推理（适合家用独显长期离线跑）
- **显卡**：NVIDIA GPU ≥ 6 GB 显存（实测 **RTX 5060 Laptop 8 GB / Blackwell `sm_120`** 与 RTX 30/40 系列均适用）
- **CUDA 驱动**：RTX 50 系列需 PyTorch `cu128`（驱动支持 CUDA 12.8+）；RTX 30/40 可用 `cu124`/`cu128`
- **Python**：推荐 **Python 3.10 或 3.11 (64-bit)**
- **磁盘空间**：至少预留 **15 GB**（`local_gptsovits_setup.ps1` 默认装在 `D:\cks-gptsovits-runtime`，避免撑爆 C 盘）

---

## 🚀 快速开始

先下载 [源码 ZIP](https://github.com/syjp933-1/cks-gptsovits-voice/archive/refs/heads/main.zip) 并解压，或者运行以下命令。后续命令都从项目根目录执行。

```powershell
git clone https://github.com/syjp933-1/cks-gptsovits-voice.git
cd cks-gptsovits-voice
```

<a id="prepare-data"></a>
### 步骤一：准备纯净人声训练素材（约 1 分钟）

准备一段 5~15 分钟的纯净无配乐干声 WAV/FLAC（本项目使用 9 分 24 秒纯净历史人声母带，未随代码仓分发），运行离线切片打包脚本：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements_client.txt

python dataset_prep\prepare_cks_dataset.py --input "你的纯人声母带.wav" --out "dataset_prep\out"
```

若使用自己的录音，请先将 `dataset_prep/official_speech_1945.txt` 替换成对应的 UTF-8 文稿，或将该文件移出目录以仅使用 ASR 转写。上传包内含切片、参考原声和可执行的网关代码，请只在自己的 Colab 中运行自己生成的包。更新代码后需重新打包，尤其不要沿用带旧版口令逻辑的 ZIP。

执行后会在 `dataset_prep/out/` 生成：
- `slices/`：全部 32 kHz 归一化短句切片
- `refs/`：自动按信噪比与时长选出的 Top-3 黄金参考音频
- `cks_slices_for_colab.zip`：包含切片 + 校对文稿 + 网关代码的单文件上传包（约 25~30 MB）

---

### 步骤二：在 Google Colab 上一键微调并拉起公网服务（约 10 分钟）

1. 打开 [Google Colab](https://colab.research.google.com/)，点击 **文件 → 上传笔记本**，上传 [`colab/CKS_GPT_SoVITS_Colab_AllInOne.ipynb`](colab/CKS_GPT_SoVITS_Colab_AllInOne.ipynb)。
2. 顶部菜单 **代码执行程序 → 更改运行时类型 → 硬件加速器选 GPU（推荐 L4，T4 亦可）**。
3. 依次运行 **Cell 1 ~ Cell 6**：
   - **Cell 1**：安装精简纯轮子依赖、下载 `GPT-SoVITS v2ProPlus` 底座与 `G2PW` 字典、执行全链路自检。
     > ⚠️ 若 Cell 1 末尾提示 Colab 预加载了 `numpy 2.x`，请点一次 **代码执行程序 → 重新启动会话**（`/content/` 下的文件不会丢失），然后直接从 **Cell 2** 继续！
   - **Cell 2**：点击选择文件上传 `cks_slices_for_colab.zip` 并自动解包。
   - **Cell 3**：从 HuggingFace 极速加载 `FunAudioLLM/SenseVoiceSmall` 转写全部切片，并与参考文稿做拼音模糊对齐。
   - **Cell 4**：执行 `1A/1B/1B+/1C` 特征提取，自动微调 SoVITS（12 epochs）与 GPT（15 epochs）。
   - **Cell 5**：试听 3 句合成样音，并自动导出下载 `cks_finetuned_weights.zip`（约 290 MB，可用于后续本地 GPU 部署）。
   - **Cell 6（可选）** 启动云端网关并通过 Cloudflare Quick Tunnel 开放临时公网入口。复制输出里的 HTTPS 地址和随机口令，分别填入浏览器或客户端。只训练模型时运行到 Cell 5 即可。

> 权重 ZIP 含参考原声。Google Drive 备份默认关闭。不要分享运行日志或包含口令、音频的笔记本输出。使用完毕后断开并删除 Colab 运行时，关闭临时隧道。

---

<a id="connect"></a>
### 步骤三：三种使用方式（浏览器 / 桌面客户端 + 微信游戏 / 本地 GPU）

#### 方式 A：网吧 / 手机浏览器 0 安装直连
在浏览器中打开 Cell 6 打印的 HTTPS 地址。在「访问令牌」中单独粘贴口令，点「刷新连接」。显示在线后，开启自动说话模式并授权麦克风，也可以输入文字试听。

#### 方式 B：Windows 轻量桌面客户端 + 微信 PC / 游戏开麦
1. 安装客户端依赖（仅 5 个纯 CPU 包）：
   ```powershell
   pip install -r requirements_client.txt
   ```
2. 双击 [`client/launch_client.bat`](client/launch_client.bat) 启动桌面端：
   - **服务地址**：粘贴 Colab 打印的 `客户端地址`（或本地 `http://127.0.0.1:8765`），**口令**填本次启动时显示的随机值，点 **🔍 测速/验活**。
   - **收音麦克风**：选电脑自带/USB 物理麦克风（⚠️ **绝对不要选 `CABLE Output`，也不要选蓝牙 `Hands-Free`！**）。
   - **耳机监听**：勾选并选你的有线耳机或蓝牙立体声耳机（A2DP）。
   - **虚拟麦输出**：安装 [VB-Cable](https://vb-audio.com/Cable/) 后勾选并选 `CABLE Input (VB-Audio Virtual Cable)`。
   - 点击 **▶ 启动音频引擎**，开启 **自动停顿触发** 或按住全局 **`F8`** 说话！

👉 **微信收不到音 / 听不到对方说话 / 蓝牙音质变糊 / 用完恢复电脑正常声音**，请务必阅读：
[**微信与游戏虚拟麦完整配置与排坑指南 `docs/WECHAT_AND_GAMING_AUDIO_GUIDE.md`**](docs/WECHAT_AND_GAMING_AUDIO_GUIDE.md)

#### 方式 C：本地 NVIDIA GPU 离线部署（无需一直开 Colab）
把 Colab Cell 5 下载的 `cks_finetuned_weights.zip` 放到本地后：

```powershell
# 1. 一键安装本地 GPU 运行环境（默认安装到 D:\cks-gptsovits-runtime，不占 C 盘）
# 国内网络建议追加 -UseHFMirror
powershell -ExecutionPolicy Bypass -File server\local_gptsovits_setup.ps1 -UseHFMirror

# 2. 首次启动并自动解压权重（加 --tunnel 可同时暴露公网给网吧使用）
D:\cks-gptsovits-runtime\venv\Scripts\python.exe server\local_server.py `
    --weights-zip "你的路径\cks_finetuned_weights.zip" `
    --asr sensevoice --port 8765

# 后续直接双击 server\start_local_server.bat 即可启动
```

本地服务默认只监听 `127.0.0.1`。每次重启请重新填写终端显示的口令，客户端不会保存。API 调用请使用 `X-Auth-Token` 或 `Authorization: Bearer …` 请求头。请勿在网址里附带口令。

---

<a id="offline-tests"></a>
## 🧪 运行离线自动化测试

不需要 GPU 即可验证切句算法、拼音对齐、VAD 断句及 FastAPI 流式网关端到端链路：

```powershell
pip install -r requirements_client.txt
pip install fastapi uvicorn python-multipart pyyaml httpx pytest pypinyin
python -m pytest -v
```

测试使用模拟识别和合成后端。全新克隆会自动跳过一项依赖本地历史录音切片的检查。还可以用 `python server/local_server.py --mock --runtime-root runtime` 启动模拟服务，在浏览器打开 `http://127.0.0.1:8765`，输入启动时显示的口令体验请求流程。模拟输出是测试信号。

---

## ❓ 常见问题速查

| 现象 | 原因 | 解决方法 |
| :--- | :--- | :--- |
| Colab Cell 3 报 `numpy.dtype size changed` | Colab 启动内核时预载了 `numpy 2.x`，Cell 1 降级为 `1.26.4` 后内核内存仍是旧版 | 点一次 **代码执行程序 → 重新启动会话**，直接从 **Cell 2** 继续（数据已持久化到 `/content/cks_data/state.json`，不会丢失） |
| 识别日志疯狂刷「我。」「嗯。」且循环回声 | 客户端把 **收音麦克风** 错选成了 `CABLE Output`，或者设备索引错乱 | 点击 **🔄 刷新设备**，确保收音麦克风选物理麦（如 `麦克风阵列`），切勿选 `CABLE Output` |
| 微信语音发出去没声音，但耳机里听得到 | ① Windows 声音里 `CABLE Output` 硬件被静音；② 微信吃的是 Windows「默认通讯设备」而非普通默认设备 | 详见 [`docs/WECHAT_AND_GAMING_AUDIO_GUIDE.md`](docs/WECHAT_AND_GAMING_AUDIO_GUIDE.md) |
| 微信里对方听得到我，但我听不到对方 | Windows 音量合成器里 `Weixin.exe` 单独被拉成 `0%`，或默认通讯输出被切成了 `CABLE Input` | 同上，打开 **设置 → 系统 → 声音 → 音量合成器** 恢复微信音量并将耳机设为默认输出 + 默认通讯输出 |
| Colab 重跑 Cell 6 报 `Error 1033` / `address already in use` | 上一次网关进程残留占用 `8765`/`9880` 端口 | 本仓库最新版 Cell 6 已内置 `pkill -9` 自动清理，重新运行 Cell 6 并复制新生成的公网链接即可 |

---

## 🙏 致谢与上游开源项目

- [RVC-Boss/GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) — 核心少样本语音克隆与 `v2ProPlus` 流式 TTS 架构
- [FunAudioLLM/SenseVoice](https://github.com/FunAudioLLM/SenseVoice) & [modelscope/FunASR](https://github.com/modelscope/FunASR) — 超低延迟中文语音识别
- [Cloudflare Tunnel (`cloudflared`)](https://github.com/cloudflare/cloudflared) — 零配置公网 HTTPS 隧道
- [VB-Audio Virtual Cable](https://vb-audio.com/Cable/) — Windows 虚拟声卡路由（第三方免费软件，请从官网获取）

---

## 📄 开源协议

本项目代码采用 [MIT License](LICENSE) 开源。`dataset_prep/official_speech_1945.txt` 为项目使用的历史讲话校对稿，未核验其底本版本。历史语料、上游模型和第三方工具不在本项目的 MIT 授权范围内。
