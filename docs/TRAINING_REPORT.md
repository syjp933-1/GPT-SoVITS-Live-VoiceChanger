# 📈 完整训练报告、参数配置与 Colab 排坑实录

本报告整理了原实验的设备、训练参数、延迟记录和 Colab 环境问题。录音与权重未公开，文中的样本数量、耗时和识别结果仅对应当时的 9 分 24 秒历史语音实验。更换素材、GPU 或上游依赖后，结果会有所不同。

---

## 1. 数据集预处理工艺（`dataset_prep/prepare_cks_dataset.py`）

### 1.1 原始母带规格
- **音频时长**：9 分 24 秒（`563.82 s`）
- **格式**：44.1 kHz、单声道（Mono）、24-bit PCM 无配乐纯人声干声（已提前做人声分离与底噪清理）
- **内容特点**：1945 年历史广播演讲，典型浙江宁波/奉化官话口音（平翘舌、尖团音、入声短促收尾与显著顿挫节奏）

### 1.2 自动切片与声学筛选算法
`dataset_prep/prepare_cks_dataset.py` 采用纯确定性 DSP 流水线，无需 GPU：
1. **重采样**：`scipy.signal.resample_poly` 多相抗混叠滤波重采样至 **`32000 Hz`**（精确匹配 `GPT-SoVITS v2ProPlus` 原生训练采样率，避免训练期二次插值失真）。
2. **80 Hz 高通去直流/低频隆隆声**：4 阶零相位 Butterworth 滤波（`sosfiltfilt`），消除老式录音低频直流偏置与风噪。
3. **自适应底噪能量 VAD 切句**：
   - 20 ms 帧长 / 10 ms 帧移，以整段音频 RMS dB 的低分位数估计底噪门限；
   - 智能合并相邻短停顿子句，硬控每条切片时长在 **`3.0 s ~ 9.0 s`** 之间（最佳 GPT-SoVITS 参考与微调区间，兼顾显存与上下文韵律完整度）；
   - 首尾加 15 ms 余弦淡入淡出防爆音，峰值统一归一化至 **`-1.5 dBFS`**（`0.84` 幅度），输出 `16-bit PCM WAV`。
4. **Top-3 黄金参考音频自动打分**：综合估算信噪比（SNR）、有效 RMS 响度及 4.5~6.0 秒黄金参考时长，自动挑出最干净的 3 条放入 `refs/`。

### 1.3 真实产出数据集统计
| 指标 | 实测数值 |
| :--- | :--- |
| 有效切片数量 | **79 条** (`cks_001.wav` ~ `cks_079.wav`) |
| 切片总时长 | **506.12 秒**（8 分 26 秒，占原始母带有效语音 89.8%） |
| 单条时长分布 | 最短 **`3.40 s`** / 中位数 **`6.60 s`** / 最长 **`8.58 s`** |
| 估计信噪比（SNR） | **`50.3 ~ 54.2 dB`** |
| 输出峰值电平 | 统一 **`-1.51 dBFS`**（无任何削波） |
| 推荐 Top-3 参考音频 | `cks_047.wav` (`5.28 s`, SNR `54.18 dB`)、`cks_007.wav` (`5.06 s`, SNR `53.14 dB`)、`cks_054.wav` (`5.26 s`, SNR `53.69 dB`) |
| Colab 上传包大小 | `cks_slices_for_colab.zip` ≈ **26.88 MB** |

---

## 2. 文本转写与方言校对（`colab/align_cks_transcript.py`）

### 2.1 为什么要做拼音模糊对齐？
通用普通话 ASR 听奉化/宁波官话时，很容易出现同音/近音误字（例如把「敌军」「盟邦」听成「铁军」「门帮」）。如果在微调时把大量错误汉字喂给 GPT-SoVITS，模型在推理时把普通话汉字映射到目标声学特征的对应关系就会发散。

### 2.2 对齐策略
1. Cell 3 使用 HuggingFace 上托管的 **`FunAudioLLM/SenseVoiceSmall`**（`hub="hf"`，免 ModelScope 跨国限速，25 秒内下完）对 79 条切片做初步转写。
2. [`colab/align_cks_transcript.py`](../colab/align_cks_transcript.py) 将每条 ASR 识别结果与 `dataset_prep/official_speech_1945.txt` 滑动窗口比对（融合字符相似度与 `pypinyin` 无声调拼音相似度，默认阈值 `min_similarity=0.56`）：
   - 相似度 ≥ 0.56 时替换为标准历史原文（保留正确字形 + 正确标点）；
   - 低于阈值时保守回退 ASR 原文，避免错位对齐污染训练样本。

### 2.3 实测发现与 v2 进阶优化建议
在我们实际训练完导出的 `meta.json` 中，排名第一的参考音频 `ref_01_cks_047.wav` 由于奉化口音极浓，ASR 识别为 `"今天，铁军已被我们门帮共同打倒了。"`（对应原文 `"今天，敌军已被我们盟邦共同打倒了。"`），因相似度略低于 0.56 而保留了 ASR 文本。
- **实际听感**：声音与奉化口音已经非常像，推理稳定；
- **进一步提纯建议**：如果你要二次微调追求极致发音准确度，建议在 Cell 3 跑完后人工核对并修正 `cks_train.list` 中前 3 条参考音频的文本，或将 `min_similarity` 调低至 `0.45~0.50` 并人工抽检 `aligned` 预览表。

---

## 3. 模型架构与微调超参数

### 3.1 为什么选择 `GPT-SoVITS v2ProPlus`？
| 候选版本 | 架构特征 | 推理速度 / 流式支持 | 显存占用 | 选型结论 |
| :--- | :--- | :--- | :--- | :--- |
| `v2` | 基础 T2S GPT + VITS2 | 快，支持流式 | ~2.5 GB | 声纹精细度略逊 `v2ProPlus` |
| **`v2ProPlus`** | **T2S GPT + VITS2 + `ERes2NetV2` 声纹编码器 + 高清声码器** | **极快，原生支持 `gpt_streaming=True, streaming_mode=2`** | **~3.0 GB** | **✅ 最佳平衡（音色 + 口音 + 低延迟 + 8GB 显卡可本地跑）** |
| `v3` / `v4` | 引入 CFM Diffusion / LoRA | 扩散采样步数多，流式首包延迟明显更高 | ~4.5~6 GB | 离线精修配音好，不适合 1 秒级实时开麦 |

### 3.2 完整训练超参数清单
| 阶段 | 参数项 | 实际取值 | 说明 |
| :--- | :--- | :--- | :--- |
| **硬件环境** | GPU | **Google Colab NVIDIA L4 (22.0 GB VRAM)** | T4 (15 GB) 自动降 batch，A100 (40 GB) 自动升 batch |
| **预训练底座** | Text BERT | `chinese-roberta-wwm-ext-large` | 中文上下文语义特征 |
| | SSL 声学特征 | `chinese-hubert-base` | 语音内容表征 |
| | 说话人声纹 (SV) | `pretrained_eres2netv2w24s4ep4.ckpt` | `v2ProPlus` 专属高保真声纹向量 |
| | SoVITS 底座 | `v2Pro/s2Gv2ProPlus.pth` / `s2Dv2ProPlus.pth` | `v2ProPlus` 生成器与判别器底模 |
| | GPT 底座 | `gsv-v2final-pretrained/s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt` | 语义 Token 自回归底模 |
| **数据预处理** | 1A 文本音素 | `1-get-text.py` (`version=v2ProPlus`, `G2PWModel`) | 多音字消歧与音素对齐 |
| | 1B 声学与 32k | `2-get-hubert-wav32k.py` | 提取 HuBERT 特征与 32 kHz 波形 |
| | 1B+ 声纹 | `2-get-sv.py` | 提取 ERes2NetV2 声纹嵌入 |
| | 1C 语义 Token | `3-get-semantic.py` | 提取 VQ 语义码本索引 |
| **Stage 1: SoVITS 微调** | 脚本 | `GPT_SoVITS/s2_train.py` (`v2ProPlus` 配置) | 决定声带音色、共振峰与呼吸质感 |
| | `epochs` | **`12`** | 约 8.5 分钟数据 12 轮即可充分收敛且不过拟合 |
| | `batch_size` | **`8`**（按显存自动适配：≥35G→12，≥20G→8，≥14G→4，其余→2） | L4 上共 **252 steps** |
| | `fp16_run` | `True` | 混合精度加速 |
| | `save_every_epoch` | `4`（`if_save_latest=True`） | 仅保留关键检查点节省磁盘 |
| | 输出权重 | `cks_1945_e12_s252.pth` (**164.76 MB**) | — |
| **Stage 2: GPT (T2S) 微调** | 脚本 | `GPT_SoVITS/s1_train.py` | **决定宁波/奉化口音、平翘舌、断句节奏与顿挫腔调** |
| | `epochs` | **`15`** | 15 轮足以牢牢习得奉化官话语调 |
| | `batch_size` | **`6`**（按显存自动适配：≥35G→10，≥20G→6，≥14G→4，其余→2） | — |
| | `precision` | `16-mixed` | PyTorch Lightning FP16 |
| | `save_every_n_epoch` | `5` | — |
| | 输出权重 | `cks_1945-e15.ckpt` (**148.12 MB**) | — |

---

## 4. 实时推理配置与实测延迟

### 4.1 推理端核心参数（`server/gateway_core.py` & `colab/colab_realtime_gateway.py`）
- **ASR 模型**：`FunAudioLLM/SenseVoiceSmall`（`hub="hf"`，GPU `cuda:0`，`use_itn=True`，在 `starlette.concurrency.run_in_threadpool` 线程池执行，绝不阻塞 FastAPI 事件循环与 `/health` 心跳）
- **TTS 流式参数**：
  - `text_lang="zh"`, `prompt_lang="zh"`
  - `text_split_method="cut5"`（按标点切句加速首包）
  - `streaming_mode=2`（真语义级流式分块吐出，不等整句合成完就开始播放）
  - `media_type="wav"`, `speed_factor=1.0`, `top_k=15`, `top_p=1.0`, `temperature=1.0`
- **后处理润色（可选）**：`vintage_mix=0.0~1.0`（默认 `0.15`），通过 `server/dsp_polish.py` 施加轻微 1945 中波电台带通与电子管软饱和，进一步增强年代感。

### 4.2 实机端到端延迟记录（Google Colab L4 → Cloudflare Quick Tunnel → Windows 客户端）

在真实公网跨洋链路下（非本地回环），预热后连续测试实测数据：

| 轮次 | 服务端 ASR 耗时 | 首包音频到达（TTFA） | 整句流式完成总耗时 | 备注 |
| :---: | :---: | :---: | :---: | :--- |
| 首次冷启动 | `532.1 ms` | `14.3 s` | `14.9 s` | 首次下载/JIT 编译热身（最新版 Cell 6 已改为启动前自动预热） |
| 第 2 句 | **`109.4 ms`** | **`1235 ms`** | **`1713 ms`** | 正常流式 |
| 第 3 句 | **`112.0 ms`** | **`845 ms`** | **`1349 ms`** | 正常流式 |
| 第 4 句 | **`122.3 ms`** | **`818 ms`** | **`1297 ms`** | 正常流式 |
| 第 5 句 | **`117.6 ms`** | **`1238 ms`** | **`1650 ms`** | 正常流式 |

> 💡 **提示**：如果部署在本地 NVIDIA GPU（例如 RTX 5060 / 4060 / 3060），去掉跨洋隧道网络往返后，首包延迟通常可进一步压低至 **400~700 ms**。

---

## 5. Colab 与 Python 3.12/3.13 真实排坑大全（已全部固化到代码中）

以下是本项目在 Google Colab 实机上真实遇到并彻底攻克的 10 个大坑，均已直接固化进 [`colab/build_colab_notebook.py`](../colab/build_colab_notebook.py) 与 [`server/local_gptsovits_setup.ps1`](../server/local_gptsovits_setup.ps1)：

1. **官方 `requirements.txt` 源码编译崩盘（`--no-binary=opencc`、`python_mecab_ko`、`pyopenjtalk`、`jieba_fast`）**
   - **根因**：官方依赖表强制源码编译 `opencc` 和韩/日/粤语分词器，在 Colab Linux Python 3.12/3.13 上必然编译失败，导致 `pip` 事务整体中止，连带漏装 `x_transformers`、`rotary_embedding_torch`、`peft`、`pytorch-lightning` 等核心包。
   - **解法**：完全放弃盲装 `-r requirements.txt`，改用全预编译纯轮子白名单 `CORE_PKGS`；中文繁简转换改用纯 Python `opencc-python-reimplemented`；创建 2 行 `jieba_fast -> jieba` 兼容垫片目录；严禁覆盖 Colab 原生 CUDA `torch`/`torchaudio`。
2. **`tools/my_utils.py` 顶层硬依赖 `import gradio as gr`**
   - **根因**：哪怕只跑命令行特征提取脚本 `1-get-text.py` ~ `3-get-semantic.py`，也会因 `tools/my_utils.py` 触发 `gradio` 缺失报错，而强装 `gradio<5` 会引发 40+ 依赖版本冲突。
   - **解法**：在仓库根目录写入 3 行最小 `gradio.py` 垫片（提供 `Warning`/`Info`/`Error`）。
3. **Colab 预装 `tensorflow` + `ml_dtypes` 引发 NumPy 2.0 C-API 崩溃**
   - **根因**：为兼容 `librosa==0.10.2` 将 `numpy` 降级到 `1.26.4` 后，`transformers` 会在 import 时探测 Colab 预装的 `tensorflow`，其内部 `ml_dtypes` 针对 NumPy 2.0 编译，直接抛出 `RuntimeError: module was compiled against NumPy C-API version 0x12`。
   - **解法**：Cell 1 显式 `pip uninstall -y tensorflow tf-keras`，并在 `site-packages/usercustomize.py` 强制设置 `USE_TF=0`、`USE_FLAX=0`、`TRANSFORMERS_NO_TF=1`。
4. **Jupyter 内核启动时已把 `numpy 2.x` 缓存在内存中（Cell 3 报 `numpy.dtype size changed`）**
   - **根因**：子进程自检看到的是新装的 `numpy 1.26.4`，但当前 Colab Jupyter 内核进程内存里仍驻留启动前加载的 `numpy 2.x`。
   - **解法**：将所有步骤状态持久化写入 `/content/cks_data/state.json`，Cell 1 检测到内核内存中为 `numpy 2.x` 时给出明确提示：点一次 **代码执行程序 → 重新启动会话**，直接从 **Cell 2** 继续，零文件丢失。
5. **Python 3.12+ 移除 `distutils` & `torchaudio>=2.9` 强制要求 `torchcodec`**
   - **解法**：在 `usercustomize.py` 中自动把 `setuptools._distutils` 注册为 `distutils`，并为 `torchaudio.load` 注入无损 `soundfile` 回退补丁。
6. **Cell 5 推理报错 `No module named 'resampy'`**
   - **根因**：`GPT_SoVITS/TTS_infer_pack/TTS.py` 的 `_resampy_gpu_filter` 懒加载 `resampy`，仅在做真实音频推理时触发。
   - **解法**：将 `resampy` 加入 Cell 1 核心依赖、全链路自检以及本地安装脚本。
7. **ModelScope (`modelscope.cn`) 在美国 Colab 机房被限速至 `1.16 MB/s`（下载 881 MB 预计 12 分钟+）**
   - **解法**：Colab 路径统一切换为 HuggingFace `FunAudioLLM/SenseVoiceSmall`（`hub="hf"`，实测 ~100 MB/s，25 秒下完）。
8. **同步 ASR 阻塞 FastAPI 事件循环引发 60 秒超时**
   - **解法**：在 `server/gateway_core.py` 中使用 `await run_in_threadpool(...)` 执行 ASR 转写，且 Cell 6 启动网关前先预热加载模型，避免首个请求冷启动超时。
9. **Colab 重跑 Cell 6 报 `Errno 98: address already in use` 与 Cloudflare `Error 1033`**
   - **根因**：手动停止 Cell 6 后，后台 `api_v2.py` 与 `uvicorn` 僵尸进程仍占着 `9880`/`8765` 端口。
   - **解法**：Cell 6 开头改用纯 Python `subprocess.run(["pkill", "-9", "-f", "api_v2|colab_realtime_gateway|cloudflared"], check=False)` 自动清场。
10. **Colab `faster-whisper` (`ctranslate2`) CUDA 动态库不兼容返回 HTTP 500**
    - **解法**：默认改用纯 PyTorch 原生的 `FunAudioLLM/SenseVoiceSmall`（`hub="hf"`），零额外 CUDA 扩展依赖，且中文识别速度更快（~110 ms）。
