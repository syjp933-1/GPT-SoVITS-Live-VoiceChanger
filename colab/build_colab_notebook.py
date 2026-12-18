"""
build_colab_notebook.py — Bulletproof Google Colab Notebook Builder (v3 · Universal MP3 Edition)
for Real-Time AI Voice & Accent Cloning (SenseVoiceSmall + GPT-SoVITS v2ProPlus).

Key guarantees (verified against upstream RVC-Boss/GPT-SoVITS imports):
  - Zero local Python required: upload ANY single or multiple .mp3/.wav/.flac/.m4a/.mp4 files
    (or a pre-sliced .zip bundle) directly in Colab Cell 2!
  - Optional one-click Demucs BGM removal (`REMOVE_BGM=True`) for audio with background music
  - Automatically pulls this repo's dataset slicer & real-time gateway kit into `/content/voice_kit`
  - Decoupled from fixed historical transcripts: uses pure SenseVoice ASR by default, with optional
    custom UTF-8 reference transcript fuzzy alignment
  - Explicit curated pure-wheel dependency list (zero broken C++/CMake builds, preserves Colab CUDA torch)
  - Pure-Python `opencc-python-reimplemented`, `jieba_fast` -> `jieba` shim, `gradio` minimal shim,
    `sitecustomize.py` Python 3.12+ `distutils` & `torchaudio.load` torchcodec fallback
  - Runs an end-to-end subprocess smoke test in Cell 1 before training
"""

from __future__ import annotations

import json
from pathlib import Path


def md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.rstrip("\n").splitlines()],
    }


def code_cell(code: str) -> dict:
    lines = code.rstrip("\n").splitlines()
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in lines[:-1]] + ([lines[-1]] if lines else []),
    }


def build_notebook() -> dict:
    cells = [
        md_cell(
            """# 🎙️ 上传一段 MP3，10 分钟免费炼出「任意人物」实时 AI 变声器 (v3)

> **SenseVoiceSmall (~110ms) + GPT-SoVITS v2ProPlus 全链路实时变声与口音克隆**
>
> ### 🚀 零本地环境，三步搞定：
> 1. 顶部菜单 **`代码执行程序 (Runtime)` → `更改运行时类型`** → 硬件加速器选 **`L4 / T4 / A100 GPU`**。
> 2. 依次运行 **Cell 1 → Cell 6**（全流程约 **8~10 分钟**）：
>    - **Cell 2 支持直接上传单个或多个 `.mp3 / .wav / .m4a / .flac / .mp4`**（3~15 分钟单人声最佳），无需本地装 Python！如果音频带背景音乐，勾选 `REMOVE_BGM` 即可一键分离纯净人声。
>    - 也完全兼容本地预先打包的 `*_slices_for_colab.zip`。
> 3. **Cell 6** 会直接吐出 **Cloudflare 免费公网 HTTPS 链接 + 随机安全口令**，手机/网吧浏览器直接开口变声，或粘贴到 Windows 客户端接入 **微信 PC / 游戏开麦**！"""
        ),
        code_cell(
            r"""# @title 1. 检查 GPU + 安装零编译冲突中文环境 + 下载底模与工具包 + 真机自检（约 2~3 分钟）
import os, sys, site, subprocess
from pathlib import Path

KIT_REPO_URL = "https://github.com/syjp933-1/cks-gptsovits-voice.git"  # @param {type:'string'}

def run_cmd(cmd, shell=False, check=True, env=None, cwd=None):
    p = subprocess.run(cmd, shell=shell, env=env, cwd=cwd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if p.returncode != 0:
        print(p.stdout[-4000:] if p.stdout else "(no output)")
        if check:
            raise RuntimeError(f"命令失败 (exit={p.returncode}): {cmd}")
    elif p.stdout and "全链路自检" in p.stdout:
        print(p.stdout.strip())
    return p.returncode

# 1) 检查 GPU（纯系统命令，绝不提前 import torch/numpy）
gpu_out = subprocess.run(["nvidia-smi"], capture_output=True, text=True)
assert gpu_out.returncode == 0, "❌ 未开启 GPU！请点击顶部 Runtime -> Change runtime type -> 选择 L4 / T4 / A100 GPU！"
for line in gpu_out.stdout.splitlines():
    if any(k in line for k in ("Tesla", "L4", "A100", "T4", "V100", "RTX", "H100", "MiB")):
        print(line)

# 2) 安装系统音频与高速下载工具
print("🔧 [1/5] 安装 ffmpeg / aria2 / unzip ...")
run_cmd("apt-get -qq update && apt-get -qq install -y ffmpeg sox libsox-dev aria2 unzip > /dev/null", shell=True)

# 3) 克隆官方 GPT-SoVITS 与本项目实时变声工具包
REPO = Path("/content/GPT-SoVITS")
if not REPO.exists():
    run_cmd(["git", "clone", "--depth", "1", "https://github.com/RVC-Boss/GPT-SoVITS.git", str(REPO)])

KIT_REPO = Path("/content/voice_kit")
if not KIT_REPO.exists():
    run_cmd(["git", "clone", "--depth", "1", KIT_REPO_URL, str(KIT_REPO)])
else:
    run_cmd(["git", "-C", str(KIT_REPO), "pull", "--ff-only"], check=False)

os.chdir(str(REPO))

# 4) 一次性安装精简、全预编译、无冲突的中文 GPT-SoVITS + FunASR + FastAPI 依赖
#    (刻意保留 Colab 原生 CUDA-matched torch & torchaudio，绝不覆盖!)
CORE_PKGS = [
    "numpy<2.0",
    "scipy",
    "pandas<3.0",
    "librosa==0.10.2",
    "resampy",
    "numba",
    "soundfile",
    "ffmpeg-python",
    "av>=11",
    "tensorboard",
    "pytorch-lightning>=2.4",
    "torchmetrics<=1.5",
    "transformers>=4.51,<5",
    "peft<0.18.0",
    "x_transformers",
    "rotary_embedding_torch",
    "onnxruntime-gpu",
    "sentencepiece",
    "chardet",
    "PyYAML",
    "psutil",
    "tqdm",
    "funasr>=1.3.7",
    "modelscope",
    "cn2an",
    "pypinyin",
    "jieba",
    "g2p_en",
    "split-lang",
    "fast_langdetect>=0.3.1",
    "wordsegment",
    "opencc-python-reimplemented",
    "pydantic<=2.10.6",
    "fastapi>=0.115.2",
    "uvicorn",
    "python-multipart",
    "requests",
    "ctranslate2>=4.0,<5",
]
print("📦 [2/5] 安装全部中文训练与推理核心依赖（全预编译轮子，无源码编译坑）...")
run_cmd([sys.executable, "-m", "pip", "install", "--progress-bar", "off", "-q", "--upgrade", "pip", "setuptools", "wheel"])
run_cmd([sys.executable, "-m", "pip", "install", "--progress-bar", "off", "--prefer-binary", "-q", *CORE_PKGS])
run_cmd([sys.executable, "-m", "pip", "install", "--progress-bar", "off", "-q", "--no-deps", "faster-whisper"])
run_cmd([sys.executable, "-m", "pip", "install", "--progress-bar", "off", "-q", "torchcodec"], check=False)
# 卸载 Colab 预装的 tensorflow（它针对 numpy 2.0 编译，GPT-SoVITS 全程 PyTorch 不用它，留着会让 transformers 误触发导入崩溃）
run_cmd([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "tensorflow", "tf-keras"], check=False)
os.environ["USE_TF"] = "0"
os.environ["USE_FLAX"] = "0"
os.environ["TRANSFORMERS_NO_TF"] = "1"

# 5) 写入零报错兼容层：jieba_fast 垫片 + gradio 极简垫片 + sitecustomize (distutils & torchaudio.load) + .pth 全局路径
print("🧩 [3/5] 写入兼容垫片与全局模块搜索路径...")
jf_dir = REPO / "jieba_fast"
jf_dir.mkdir(exist_ok=True)
(jf_dir / "__init__.py").write_text("from jieba import *\nimport jieba.posseg as posseg\n", encoding="utf-8")
(jf_dir / "posseg.py").write_text("from jieba.posseg import *\n", encoding="utf-8")

# tools/my_utils.py 顶层 import gradio as gr（仅 WebUI 告警用）；未装 gradio 时用极简垫片避免引入冲突包
has_gradio = subprocess.run([sys.executable, "-c", "import gradio"], capture_output=True).returncode == 0
if not has_gradio:
    (REPO / "gradio.py").write_text(
        "def Warning(msg, *a, **kw): print('[WARN]', msg)\n"
        "def Info(msg, *a, **kw): print('[INFO]', msg)\n"
        "def Error(msg, *a, **kw): raise RuntimeError(str(msg))\n",
        encoding="utf-8",
    )

(REPO / "sitecustomize.py").write_text(
    "import os, sys\n"
    "os.environ.setdefault('USE_TF', '0')\n"
    "os.environ.setdefault('USE_FLAX', '0')\n"
    "os.environ.setdefault('TRANSFORMERS_NO_TF', '1')\n"
    "try:\n"
    "    import setuptools._distutils as _du\n"
    "    import setuptools._distutils.util as _du_util\n"
    "    import setuptools._distutils.version as _du_ver\n"
    "    sys.modules.setdefault('distutils', _du)\n"
    "    sys.modules.setdefault('distutils.util', _du_util)\n"
    "    sys.modules.setdefault('distutils.version', _du_ver)\n"
    "except Exception:\n"
    "    pass\n"
    "try:\n"
    "    import torchaudio, soundfile as _sf, torch as _torch\n"
    "    _orig_ta_load = torchaudio.load\n"
    "    def _safe_ta_load(uri, *args, **kwargs):\n"
    "        try:\n"
    "            return _orig_ta_load(uri, *args, **kwargs)\n"
    "        except Exception as _e:\n"
    "            msg = str(_e).lower()\n"
    "            if 'torchcodec' in msg or 'backend' in msg or 'ffmpeg' in msg:\n"
    "                data, sr = _sf.read(str(uri), dtype='float32', always_2d=True)\n"
    "                return _torch.from_numpy(data.T.copy()), sr\n"
    "            raise\n"
    "    torchaudio.load = _safe_ta_load\n"
    "except Exception:\n"
    "    pass\n",
    encoding="utf-8",
)

pth_lines = [
    str(REPO),
    str(REPO / "GPT_SoVITS"),
    str(REPO / "GPT_SoVITS/BigVGAN"),
    str(REPO / "GPT_SoVITS/eres2net"),
    str(REPO / "tools"),
    str(REPO / "tools/asr"),
]
sp_dirs = [p for p in site.getsitepackages() if os.path.isdir(p)]
if sp_dirs:
    (Path(sp_dirs[0]) / "cks_gptsovits.pth").write_text("\n".join(pth_lines) + "\n", encoding="utf-8")
    (Path(sp_dirs[0]) / "usercustomize.py").write_text((REPO / "sitecustomize.py").read_text(encoding="utf-8"), encoding="utf-8")
for p in pth_lines:
    if p not in sys.path:
        sys.path.insert(0, p)

# 6) 下载官方预训练底座、G2PW 中文多音字模型、NLTK 字典与 cloudflared
print("⬇️ [4/5] 下载 GPT-SoVITS 官方预训练底座与字典（已存在自动跳过）...")
os.makedirs(REPO / "GPT_SoVITS/pretrained_models", exist_ok=True)
if not (REPO / "GPT_SoVITS/pretrained_models/sv").exists():
    run_cmd(["aria2c", "-q", "-x", "8", "-s", "8", "-d", "/content", "-o", "pretrained_models.zip",
             "https://huggingface.co/XXXXRT/GPT-SoVITS-Pretrained/resolve/main/pretrained_models.zip"])
    run_cmd(["unzip", "-q", "-o", "/content/pretrained_models.zip", "-d", str(REPO / "GPT_SoVITS")])
    os.remove("/content/pretrained_models.zip")
else:
    print("   ✅ pretrained_models 已就绪")

if not (REPO / "GPT_SoVITS/text/G2PWModel").exists():
    run_cmd(["aria2c", "-q", "-x", "8", "-s", "8", "-d", "/content", "-o", "G2PWModel.zip",
             "https://huggingface.co/XXXXRT/GPT-SoVITS-Pretrained/resolve/main/G2PWModel.zip"])
    run_cmd(["unzip", "-q", "-o", "/content/G2PWModel.zip", "-d", str(REPO / "GPT_SoVITS/text")])
    os.remove("/content/G2PWModel.zip")
else:
    print("   ✅ G2PWModel 已就绪")

if not (Path(sys.prefix) / "nltk_data").exists():
    run_cmd(["aria2c", "-q", "-x", "4", "-s", "4", "-d", "/content", "-o", "nltk_data.zip",
             "https://huggingface.co/XXXXRT/GPT-SoVITS-Pretrained/resolve/main/nltk_data.zip"])
    run_cmd(["unzip", "-q", "-o", "/content/nltk_data.zip", "-d", sys.prefix])
    os.remove("/content/nltk_data.zip")

if not os.path.exists("/usr/local/bin/cloudflared"):
    run_cmd("wget -q -O /usr/local/bin/cloudflared https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 && chmod +x /usr/local/bin/cloudflared", shell=True)

# 7) 独立子进程全链路真机自检
print("🔍 [5/5] 执行全链路真机自检（文本/G2PW + HuBERT/SV + SoVITS + GPT + TTS + FunASR + 音频加载）...")
env = os.environ.copy()
env["PYTHONPATH"] = ":".join(pth_lines)
smoke_code = r'''
import os, tempfile, numpy as np, soundfile as sf, torch, torchaudio
import librosa, resampy, pytorch_lightning, torchmetrics, peft, transformers
import x_transformers, rotary_embedding_torch, onnxruntime
import funasr, modelscope, pypinyin, cn2an, jieba_fast, jieba_fast.posseg
import ffmpeg, av, fast_langdetect, split_lang, wordsegment, fastapi, uvicorn, pandas
from opencc import OpenCC
from tools.my_utils import load_audio, clean_path
from text.cleaner import clean_text
from feature_extractor import cnhubert
from ERes2NetV2 import ERes2NetV2
import kaldi as Kaldi
from module.models import SynthesizerTrn, MultiPeriodDiscriminator
from AR.models.t2s_lightning_module import Text2SemanticLightningModule
from GPT_SoVITS.TTS_infer_pack.TTS import TTS, TTS_Config

assert torch.cuda.is_available(), "CUDA 不可用"
assert OpenCC("s2tw").convert("中国") == "中國", "OpenCC 异常"
phones, word2ph, norm_text = clean_text("大家好，今天我们来测试一下实时语音克隆！", "zh", "v2")
assert len(phones) > 10, f"clean_text 输出异常: {phones}"

tmp_wav = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
sf.write(tmp_wav, np.zeros(1600, dtype=np.float32), 16000)
w, sr = torchaudio.load(tmp_wav)
os.remove(tmp_wav)
assert sr == 16000 and w.shape[-1] == 1600, "torchaudio.load 异常"

vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
print(f"✅ 全链路自检 100% 通过！GPU={torch.cuda.get_device_name(0)} ({vram:.1f}GB) | torch={torch.__version__} | numpy={np.__version__} | clean_text音素数={len(phones)}")
'''
run_cmd([sys.executable, "-c", smoke_code], env=env, cwd=str(REPO))

if "numpy" in sys.modules and int(sys.modules["numpy"].__version__.split(".")[0]) >= 2:
    print("⚠️ 检测到 Colab 内核开机时预加载了 numpy 2.x：请点顶部【代码执行程序 -> 重新启动会话】(切勿选删除运行时！硬盘文件全保留)，重启后直接跳过 Cell 1 从 Cell 2 开始运行！")
else:
    print("🎉 第 1 步 100% 就绪！如后面 Cell 3 报 numpy.dtype size changed，点一次【重新启动会话】后直接跑 Cell 3 即可。")"""
        ),
        code_cell(
            r"""# @title 2. 🎤 上传你的 MP3 / WAV / M4A / MP4 语音包（自动切句 + 可选去背景音乐，无需本地装任何软件！）
from google.colab import files
import os, re, sys, json, shutil, zipfile, subprocess
from pathlib import Path

# ====== 自定义你的角色参数 ======
VOICE_NAME = "my_voice"  # @param {type:'string'}
# 如果上传的 MP3/MP4 带背景音乐或配乐，勾选此项自动用 Demucs 提取纯净干声（多耗时约 1~2 分钟）
REMOVE_BGM = False  # @param {type:'boolean'}
# 可选：是否额外上传一份纯文本参考文稿 .txt 做拼音模糊纠偏（绝大多数普通话/方言直接留 False 用 SenseVoice 自动标注即可）
UPLOAD_TRANSCRIPT = False  # @param {type:'boolean'}
# 如需把训练好的 ~290MB 模型额外备份到 Google Drive，请手动勾选
MOUNT_DRIVE = False  # @param {type:'boolean'}
DRIVE_SAVE_DIR = "/content/drive/MyDrive/GPT_SoVITS_LiveVoice"  # @param {type:'string'}

KIT_REPO_URL = "https://github.com/syjp933-1/cks-gptsovits-voice.git"
KIT_REPO = Path("/content/voice_kit")
if not KIT_REPO.exists():
    subprocess.run(["git", "clone", "--depth", "1", KIT_REPO_URL, str(KIT_REPO)], check=True)
if str(KIT_REPO) not in sys.path:
    sys.path.insert(0, str(KIT_REPO))

if MOUNT_DRIVE:
    try:
        from google.colab import drive
        drive.mount('/content/drive')
        os.makedirs(DRIVE_SAVE_DIR, exist_ok=True)
        print(f"💾 Google Drive 已挂载，模型备份目录: {DRIVE_SAVE_DIR}")
    except Exception as e:
        print("⚠️ 未挂载 Google Drive（不影响训练，结束后直接浏览器下载）:", e)
        MOUNT_DRIVE = False

safe_voice = re.sub(r"[^A-Za-z0-9_-]+", "_", VOICE_NAME.strip()).strip("_-")[:40] or "my_voice"

DATA_DIR = Path("/content/cks_data")
if DATA_DIR.exists():
    shutil.rmtree(DATA_DIR)
DATA_DIR.mkdir(parents=True, exist_ok=True)

RAW_DIR = Path("/content/raw_uploads")
if RAW_DIR.exists():
    shutil.rmtree(RAW_DIR)
RAW_DIR.mkdir(parents=True, exist_ok=True)

print(">>> 请选择电脑里的【任意单个或多个 MP3 / WAV / M4A / FLAC / MP4 音频】（建议 3~15 分钟单人声），或离线打包好的 .zip：")
uploaded = files.upload()
assert uploaded, "❌ 未选择任何文件，请重新运行本单元上传！"

up_names = list(uploaded.keys())
zip_files = [n for n in up_names if n.lower().endswith(".zip")]

if len(up_names) == 1 and zip_files:
    with zipfile.ZipFile(zip_files[0], "r") as zf:
        zf.extractall(DATA_DIR)
    os.remove(zip_files[0])
    manifest_p = DATA_DIR / "manifest.json"
    if manifest_p.exists():
        m = json.loads(manifest_p.read_text(encoding="utf-8"))
        if m.get("speaker") and VOICE_NAME.strip() == "my_voice":
            safe_voice = re.sub(r"[^A-Za-z0-9_-]+", "_", str(m["speaker"])).strip("_-")[:40] or safe_voice
    n_wav = len(list((DATA_DIR / "slices").glob("*.wav")))
    print(f"✅ 已解压预切片数据包: {n_wav} 条 32kHz 语音切片 (角色名={safe_voice})")
else:
    # 移动上传的音频/视频文件到 RAW_DIR 并用 ffmpeg 统一解码为 32kHz 单声道 WAV
    import numpy as np, soundfile as sf
    decoded_parts = []
    gap = np.zeros(int(0.8 * 32000), dtype=np.float32)
    for idx, fname in enumerate(sorted(up_names)):
        src_p = Path(fname)
        dst_p = RAW_DIR / src_p.name
        shutil.move(str(src_p), str(dst_p))
        if dst_p.suffix.lower() == ".txt":
            shutil.copy(dst_p, DATA_DIR / "reference_transcript.txt")
            print(f"📄 检测到参考文稿: {dst_p.name}（将在第 3 步用于对齐纠偏）")
            continue
        wav_tmp = RAW_DIR / f"decoded_{idx:03d}.wav"
        cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(dst_p), "-ac", "1", "-ar", "32000", "-c:a", "pcm_s16le", str(wav_tmp)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"❌ ffmpeg 解码 {dst_p.name} 失败: {proc.stderr}")
        arr, _ = sf.read(str(wav_tmp), dtype="float32")
        if arr.ndim > 1:
            arr = np.mean(arr, axis=1).astype(np.float32)
        if decoded_parts:
            decoded_parts.append(gap)
        decoded_parts.append(arr)
        print(f"🎧 已解码音频: {dst_p.name} ({len(arr)/32000:.1f} 秒)")

    assert decoded_parts, "❌ 未检测到有效音频文件，请上传 MP3 / WAV / M4A / FLAC / MP4！"
    merged = np.concatenate(decoded_parts)
    master_wav = RAW_DIR / "master_32k.wav"
    sf.write(str(master_wav), merged, 32000, subtype="PCM_16")
    print(f"📊 原始音频总时长: {len(merged)/32000:.1f} 秒")

    if REMOVE_BGM:
        print("🧹 正在使用 Demucs (htdemucs) 分离纯净人声，去除背景音乐（约 1~2 分钟）...")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "demucs"], check=True)
        demucs_out = Path("/content/demucs_out")
        if demucs_out.exists():
            shutil.rmtree(demucs_out)
        subprocess.run(
            [sys.executable, "-m", "demucs", "--two-stems=vocals", "-n", "htdemucs", "-o", str(demucs_out), str(master_wav)],
            check=True,
        )
        vocals_cands = list(demucs_out.rglob("vocals.wav"))
        assert vocals_cands, "❌ Demucs 未生成 vocals.wav，请检查日志。"
        master_wav = vocals_cands[0]
        print(f"✅ 已完成人声分离: {master_wav}")

    from dataset_prep.prepare_cks_dataset import prepare_dataset
    res = prepare_dataset(str(master_wav), str(DATA_DIR), sr_out=32000, make_zip=False, speaker=safe_voice)
    print(
        f"✅ 自动切片完成: 共 {res['num_slices']} 条 32kHz 切片 | 有效总时长 {res['total_slice_duration_sec']} 秒 | "
        f"单条时长 [{res['min_dur_sec']}s ~ {res['max_dur_sec']}s]"
    )
    print("🌟 自动精选 Top-3 黄金参考音频:", [r["filename"] for r in res["recommended_refs"]])
    if res["total_slice_duration_sec"] < 45.0:
        print("⚠️ 提示：有效纯人声不足 45 秒，依然可以训练，但上传 3~10 分钟纯净人声的口音和音色还原度会大幅提升！")

# 确保实时网关代码 kit 始终就绪（无论上传单个 MP3 还是 ZIP，第 6 步都能直接启动！）
kit_dst = DATA_DIR / "kit"
for sub in ("server", "colab"):
    src_sub = KIT_REPO / sub
    dst_sub = kit_dst / sub
    if src_sub.exists() and not dst_sub.exists():
        shutil.copytree(src_sub, dst_sub)

if UPLOAD_TRANSCRIPT:
    print(">>> 请上传可选的 UTF-8 参考文本底稿 (.txt)：")
    up_txt = files.upload()
    if up_txt:
        tname = list(up_txt.keys())[0]
        shutil.move(tname, str(DATA_DIR / "reference_transcript.txt"))
        print(f"📄 已保存参考文稿: reference_transcript.txt")

has_transcript = (DATA_DIR / "reference_transcript.txt").exists() or (DATA_DIR / "official_speech_1945.txt").exists()
state = {
    "voice_name": safe_voice,
    "mount_drive": MOUNT_DRIVE,
    "drive_save_dir": DRIVE_SAVE_DIR,
    "has_transcript": has_transcript,
}
(DATA_DIR / "state.json").write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"🎉 第 2 步完成！当前角色标识: {safe_voice} | 参考底稿对齐: {'开启' if has_transcript else '关闭（使用纯 SenseVoice 自动标注）'}")"""
        ),
        code_cell(
            r"""# @title 3. FunASR SenseVoiceSmall 极速自动转写标注（约 20~30 秒）
import os, sys, re, json, gc
from pathlib import Path

for p in ["/content/GPT-SoVITS", "/content/cks_data/kit", "/content/voice_kit"]:
    if os.path.exists(p) and p not in sys.path:
        sys.path.insert(0, p)
try:
    import sitecustomize
except Exception:
    pass

import torch
from funasr import AutoModel

DATA_DIR = Path("/content/cks_data")
state_path = DATA_DIR / "state.json"
state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
voice_name = state.get("voice_name", "my_voice")

slices = sorted((DATA_DIR / "slices").glob("*.wav"))
assert len(slices) >= 3, "❌ 有效语音切片过少（不足 3 条），请确认第 2 步上传了清晰单人声音频！"

# Colab 位于海外机房，优先走 HuggingFace 源 (hub="hf") 避免 ModelScope 跨国限速
asr_model = AutoModel(model="FunAudioLLM/SenseVoiceSmall", hub="hf", device="cuda:0", disable_update=True)

tag_re = re.compile(r"<\|[^|]+\|>")
raw_pairs = []
for wav_p in slices:
    res = asr_model.generate(input=str(wav_p), language="zh", use_itn=True)
    txt = tag_re.sub("", res[0]["text"]).strip() if res else ""
    raw_pairs.append((str(wav_p), txt))

list_path = DATA_DIR / "train.list"
transcript_file = DATA_DIR / "reference_transcript.txt"
if not transcript_file.exists():
    transcript_file = DATA_DIR / "official_speech_1945.txt"

align_available = False
try:
    from colab.align_cks_transcript import align_asr_list_with_official, write_gptsovits_list
    align_available = True
except Exception:
    align_available = False

if transcript_file.exists() and align_available:
    aligned = align_asr_list_with_official(raw_pairs, transcript_file, speaker=voice_name, lang="zh", min_similarity=0.56)
    stats = write_gptsovits_list(aligned, list_path)
    print(f"📊 参考底稿对齐统计: {stats}")
    print("\n--- 前 10 条校准预览 (ASR识别 -> 最终训练文本) ---")
    for item in aligned[:10]:
        tag = "✅对齐" if item.source == "official_aligned" else "🟡保留ASR"
        print(f"[{Path(item.wav_path).name}] {tag}(sim={item.similarity}) | {item.asr_text}  ==>  {item.final_text}")
else:
    lines = [f"{p}|{voice_name}|zh|{t}" for p, t in raw_pairs if t]
    assert lines, "❌ ASR 未识别到有效文字，请确认音频清晰且包含语音。"
    list_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"✅ SenseVoice 自动标注完成: 共 {len(lines)} 条训练语料 (角色={voice_name})")
    print("\n--- 前 10 条自动标注预览 ---")
    for line in lines[:10]:
        parts = line.split("|")
        print(f"[{Path(parts[0]).name}] {parts[3]}")

ref_candidates = sorted((DATA_DIR / "refs").glob("*.wav"))
REF_AUDIO_PATH = str(ref_candidates[0]) if ref_candidates else str(slices[len(slices)//2])
ref_core = re.sub(r"^ref_\d+_", "", Path(REF_AUDIO_PATH).name)
REF_PROMPT_TEXT = ""
for line in list_path.read_text(encoding="utf-8").splitlines():
    parts = line.split("|")
    if len(parts) == 4 and Path(parts[0]).name == ref_core:
        REF_PROMPT_TEXT = parts[3]
        break
if not REF_PROMPT_TEXT:
    REF_PROMPT_TEXT = list_path.read_text(encoding="utf-8").splitlines()[0].split("|")[3]

state.update({
    "train_list_path": str(list_path),
    "ref_audio_path": REF_AUDIO_PATH,
    "ref_prompt_text": REF_PROMPT_TEXT,
})
state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")

print(f"\n🎯 精选黄金参考音频: {REF_AUDIO_PATH}")
print(f"🎯 参考文本: {REF_PROMPT_TEXT}")

del asr_model
gc.collect(); torch.cuda.empty_cache()"""
        ),
        code_cell(
            r"""# @title 4. 特征提取 (1A/1B/1B+/1C) + 微调 GPT-SoVITS v2ProPlus（L4 约 5~6 分钟 / T4 约 10 分钟）
import os, sys, json, yaml, glob, shutil, subprocess, torch
from pathlib import Path

REPO = "/content/GPT-SoVITS"
os.chdir(REPO)

VERSION = "v2ProPlus"  # @param ["v2ProPlus", "v2Pro", "v2"]
# 保持 "auto" 将自动使用第 2 步填写的 VOICE_NAME
EXP_NAME = "auto"      # @param {type:'string'}
SOVITS_EPOCHS = 12     # @param {type:'integer'}
GPT_EPOCHS = 15        # @param {type:'integer'}

state_path = Path("/content/cks_data/state.json")
state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
if not EXP_NAME.strip() or EXP_NAME.strip().lower() == "auto":
    EXP_NAME = state.get("voice_name", "my_voice")

vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
if vram_gb >= 35:
    S2_BATCH, S1_BATCH = 12, 10
elif vram_gb >= 20:
    S2_BATCH, S1_BATCH = 8, 6
elif vram_gb >= 14:
    S2_BATCH, S1_BATCH = 4, 4
else:
    S2_BATCH, S1_BATCH = 2, 2
print(f"⚙️ 自动显存配置 ({vram_gb:.1f}GB) | 角色={EXP_NAME} | SoVITS batch={S2_BATCH}, GPT batch={S1_BATCH}")

OPT_DIR = f"{REPO}/logs/{EXP_NAME}"
os.makedirs(OPT_DIR, exist_ok=True)
INP_TEXT = state.get("train_list_path", "/content/cks_data/train.list")
if not os.path.exists(INP_TEXT) and os.path.exists("/content/cks_data/cks_train.list"):
    INP_TEXT = "/content/cks_data/cks_train.list"
INP_WAV_DIR = "/content/cks_data/slices"
BERT_DIR = f"{REPO}/GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large"
HUBERT_DIR = f"{REPO}/GPT_SoVITS/pretrained_models/chinese-hubert-base"
SV_PATH = f"{REPO}/GPT_SoVITS/pretrained_models/sv/pretrained_eres2netv2w24s4ep4.ckpt"

if VERSION == "v2ProPlus":
    PRE_S1 = f"{REPO}/GPT_SoVITS/pretrained_models/s1v3.ckpt"
    PRE_S2G = f"{REPO}/GPT_SoVITS/pretrained_models/v2Pro/s2Gv2ProPlus.pth"
    PRE_S2D = f"{REPO}/GPT_SoVITS/pretrained_models/v2Pro/s2Dv2ProPlus.pth"
    S2_CFG = f"{REPO}/GPT_SoVITS/configs/s2v2ProPlus.json"
    S1_CFG = f"{REPO}/GPT_SoVITS/configs/s1longer-v2.yaml"
    S2_SAVE_ROOT = f"{REPO}/SoVITS_weights_v2ProPlus"
    S1_SAVE_ROOT = f"{REPO}/GPT_weights_v2ProPlus"
elif VERSION == "v2Pro":
    PRE_S1 = f"{REPO}/GPT_SoVITS/pretrained_models/s1v3.ckpt"
    PRE_S2G = f"{REPO}/GPT_SoVITS/pretrained_models/v2Pro/s2Gv2Pro.pth"
    PRE_S2D = f"{REPO}/GPT_SoVITS/pretrained_models/v2Pro/s2Dv2Pro.pth"
    S2_CFG = f"{REPO}/GPT_SoVITS/configs/s2v2Pro.json"
    S1_CFG = f"{REPO}/GPT_SoVITS/configs/s1longer-v2.yaml"
    S2_SAVE_ROOT = f"{REPO}/SoVITS_weights_v2Pro"
    S1_SAVE_ROOT = f"{REPO}/GPT_weights_v2Pro"
else:
    PRE_S1 = f"{REPO}/GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt"
    PRE_S2G = f"{REPO}/GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/s2G2333k.pth"
    PRE_S2D = f"{REPO}/GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/s2D2333k.pth"
    S2_CFG = f"{REPO}/GPT_SoVITS/configs/s2.json"
    S1_CFG = f"{REPO}/GPT_SoVITS/configs/s1longer-v2.yaml"
    S2_SAVE_ROOT = f"{REPO}/SoVITS_weights_v2"
    S1_SAVE_ROOT = f"{REPO}/GPT_weights_v2"

if not os.path.exists(PRE_S2D):
    cands = sorted(glob.glob(f"{os.path.dirname(PRE_S2G)}/*D*.pth"))
    if cands:
        PRE_S2D = cands[0]

for p in (PRE_S1, PRE_S2G, PRE_S2D, BERT_DIR, HUBERT_DIR):
    assert os.path.exists(p), f"❌ 缺少预训练文件: {p}"

os.makedirs(S2_SAVE_ROOT, exist_ok=True)
os.makedirs(S1_SAVE_ROOT, exist_ok=True)
os.makedirs(f"{REPO}/TEMP", exist_ok=True)

base_env = os.environ.copy()
base_env["PYTHONPATH"] = ":".join([REPO, f"{REPO}/GPT_SoVITS", f"{REPO}/GPT_SoVITS/BigVGAN", f"{REPO}/GPT_SoVITS/eres2net", f"{REPO}/tools", f"{REPO}/tools/asr"])
base_env.update({
    "is_half": "True", "version": VERSION, "_CUDA_VISIBLE_DEVICES": "0",
    "i_part": "0", "all_parts": "1", "inp_text": INP_TEXT, "inp_wav_dir": INP_WAV_DIR,
    "exp_name": EXP_NAME, "opt_dir": OPT_DIR,
    "bert_pretrained_dir": BERT_DIR, "cnhubert_base_dir": HUBERT_DIR, "sv_path": SV_PATH,
    "pretrained_s2G": PRE_S2G, "s2config_path": S2_CFG, "hz": "25hz",
})

def run_step(desc, cmd):
    print(f"\n🚀 >>> {desc} ...", flush=True)
    res = subprocess.run(cmd, cwd=REPO, env=base_env)
    if res.returncode != 0:
        raise RuntimeError(f"❌ {desc} 失败 (exit={res.returncode})")
    print(f"✅ {desc} 完成！", flush=True)

# 1A
if not os.path.exists(f"{OPT_DIR}/2-name2text.txt"):
    run_step("1A 提取文本音素与 RoBERTa 特征", [sys.executable, "-s", "GPT_SoVITS/prepare_datasets/1-get-text.py"])
    shutil.move(f"{OPT_DIR}/2-name2text-0.txt", f"{OPT_DIR}/2-name2text.txt")
else:
    print("✅ 1A 已存在，跳过")

# 1B & 1B+
run_step("1B 提取 HuBERT 声学特征与 32k 音频", [sys.executable, "-s", "GPT_SoVITS/prepare_datasets/2-get-hubert-wav32k.py"])
if "Pro" in VERSION:
    run_step("1B+ 提取 ERes2Net 说话人声纹向量", [sys.executable, "-s", "GPT_SoVITS/prepare_datasets/2-get-sv.py"])

# 1C
sem_out = f"{OPT_DIR}/6-name2semantic.tsv"
if not os.path.exists(sem_out) or os.path.getsize(sem_out) < 100:
    run_step("1C 提取语义 Token", [sys.executable, "-s", "GPT_SoVITS/prepare_datasets/3-get-semantic.py"])
    sem_part = f"{OPT_DIR}/6-name2semantic-0.tsv"
    with open(sem_part, "r", encoding="utf-8") as f:
        sem_lines = f.read().strip("\n").splitlines()
    with open(sem_out, "w", encoding="utf-8") as f:
        f.write("\n".join(["item_name\tsemantic_audio"] + sem_lines) + "\n")
    os.remove(sem_part)
else:
    print("✅ 1C 已存在，跳过")

# Stage 2: SoVITS
with open(S2_CFG, "r", encoding="utf-8") as f:
    s2_data = json.load(f)
os.makedirs(f"{OPT_DIR}/logs_s2_{VERSION}", exist_ok=True)
s2_data["train"].update({
    "batch_size": S2_BATCH, "epochs": SOVITS_EPOCHS, "text_low_lr_rate": 0.4,
    "pretrained_s2G": PRE_S2G, "pretrained_s2D": PRE_S2D,
    "if_save_latest": True, "if_save_every_weights": True, "save_every_epoch": 4,
    "gpu_numbers": "0", "grad_ckpt": False, "lora_rank": 32,
})
s2_data["model"]["version"] = VERSION
s2_data["data"]["exp_dir"] = s2_data["s2_ckpt_dir"] = OPT_DIR
s2_data["save_weight_dir"] = S2_SAVE_ROOT
s2_data["name"] = EXP_NAME
s2_data["version"] = VERSION
tmp_s2 = f"{REPO}/TEMP/tmp_s2.json"
with open(tmp_s2, "w", encoding="utf-8") as f:
    json.dump(s2_data, f, ensure_ascii=False, indent=2)
run_step(f"Stage 2 训练 SoVITS 声纹音色模型 ({SOVITS_EPOCHS} epochs)", [sys.executable, "-s", "GPT_SoVITS/s2_train.py", "--config", tmp_s2])

# Stage 1: GPT
with open(S1_CFG, "r", encoding="utf-8") as f:
    s1_data = yaml.safe_load(f)
os.makedirs(f"{OPT_DIR}/logs_s1_{VERSION}", exist_ok=True)
s1_data["train"].update({
    "batch_size": S1_BATCH, "epochs": GPT_EPOCHS, "save_every_n_epoch": 5,
    "if_save_every_weights": True, "if_save_latest": True, "if_dpo": False,
    "half_weights_save_dir": S1_SAVE_ROOT, "exp_name": EXP_NAME,
})
s1_data["pretrained_s1"] = PRE_S1
s1_data["train_semantic_path"] = sem_out
s1_data["train_phoneme_path"] = f"{OPT_DIR}/2-name2text.txt"
s1_data["output_dir"] = f"{OPT_DIR}/logs_s1_{VERSION}"
tmp_s1 = f"{REPO}/TEMP/tmp_s1.yaml"
with open(tmp_s1, "w", encoding="utf-8") as f:
    yaml.safe_dump(s1_data, f, sort_keys=False)
run_step(f"Stage 1 训练 GPT 口音与语调韵律模型 ({GPT_EPOCHS} epochs)", [sys.executable, "-s", "GPT_SoVITS/s1_train.py", "--config_file", tmp_s1])

sovits_pths = sorted(glob.glob(f"{S2_SAVE_ROOT}/{EXP_NAME}*.pth"), key=os.path.getmtime)
gpt_ckpts = sorted(glob.glob(f"{S1_SAVE_ROOT}/{EXP_NAME}*.ckpt"), key=os.path.getmtime)
assert sovits_pths and gpt_ckpts, "❌ 未找到训练产物权重，请检查上方日志！"
BEST_SOVITS = sovits_pths[-1]
BEST_GPT = gpt_ckpts[-1]

state.update({"version": VERSION, "exp_name": EXP_NAME, "best_sovits": BEST_SOVITS, "best_gpt": BEST_GPT})
state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")

print(f"\n🎉 专属声音模型 [{EXP_NAME}] 训练全部完成！")
print(f"   SoVITS 权重: {BEST_SOVITS} ({os.path.getsize(BEST_SOVITS)/1024/1024:.1f} MB)")
print(f"   GPT    权重: {BEST_GPT} ({os.path.getsize(BEST_GPT)/1024/1024:.1f} MB)")"""
        ),
        code_cell(
            r"""# @title 5. 🔊 云端即刻试听你的专属克隆声线 + 打包下载模型权重 ZIP
import os, sys, json, gc, zipfile, shutil, yaml
from pathlib import Path
from IPython.display import Audio, display
from google.colab import files
import soundfile as sf

TEST_TEXT_1 = "大家好，这是我刚刚用十分钟训练出来的专属 AI 声音，听听看像不像本人？"  # @param {type:'string'}
TEST_TEXT_2 = "兄弟们别慌，优势在我，这波团战听我指挥，直接集合推高地！"  # @param {type:'string'}
TEST_TEXT_3 = "我现在是用标准普通话说话，但连口音、停顿和语调都已经完全变成目标声音了！"  # @param {type:'string'}
AUTO_DOWNLOAD_WEIGHTS = True  # @param {type:'boolean'}

REPO = "/content/GPT-SoVITS"
os.chdir(REPO)
for p in [REPO, f"{REPO}/GPT_SoVITS", f"{REPO}/GPT_SoVITS/BigVGAN", f"{REPO}/GPT_SoVITS/eres2net", f"{REPO}/tools", "/content/cks_data/kit", "/content/voice_kit"]:
    if os.path.exists(p) and p not in sys.path:
        sys.path.insert(0, p)
try:
    import sitecustomize
except Exception:
    pass

import torch
state = json.loads(Path("/content/cks_data/state.json").read_text(encoding="utf-8"))
VERSION = state["version"]
EXP_NAME = state["exp_name"]
BEST_GPT = state["best_gpt"]
BEST_SOVITS = state["best_sovits"]
REF_AUDIO_PATH = state["ref_audio_path"]
REF_PROMPT_TEXT = state["ref_prompt_text"]

from GPT_SoVITS.TTS_infer_pack.TTS import TTS, TTS_Config

yaml_path = Path(REPO) / "GPT_SoVITS/configs/custom_tts_infer.yaml"
yaml_path.write_text(yaml.safe_dump({
    "custom": {
        "bert_base_path": f"{REPO}/GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large",
        "cnhuhbert_base_path": f"{REPO}/GPT_SoVITS/pretrained_models/chinese-hubert-base",
        "device": "cuda", "is_half": True,
        "t2s_weights_path": BEST_GPT, "vits_weights_path": BEST_SOVITS, "version": VERSION,
    }
}, sort_keys=False, allow_unicode=True), encoding="utf-8")

tts = TTS(TTS_Config(str(yaml_path)))

test_sentences = [s.strip() for s in (TEST_TEXT_1, TEST_TEXT_2, TEST_TEXT_3) if s.strip()]
for idx, txt in enumerate(test_sentences, 1):
    gen = tts.run({
        "text": txt,
        "text_lang": "zh",
        "ref_audio_path": REF_AUDIO_PATH,
        "prompt_text": REF_PROMPT_TEXT,
        "prompt_lang": "zh",
        "top_k": 12,
        "top_p": 0.9,
        "temperature": 0.85,
        "text_split_method": "cut5",
        "batch_size": 1,
        "speed_factor": 1.0,
        "parallel_infer": True,
        "streaming_mode": False,
    })
    sr, wav = next(gen)
    out_wav = f"/content/test_voice_{idx}.wav"
    sf.write(out_wav, wav, sr)
    print(f"🔊 试听 {idx}: {txt}")
    display(Audio(out_wav, rate=sr))

del tts
gc.collect(); torch.cuda.empty_cache()

bundle_zip = f"/content/{EXP_NAME}_finetuned_weights.zip"
meta = {
    "version": VERSION, "exp_name": EXP_NAME, "voice_name": EXP_NAME,
    "gpt_filename": Path(BEST_GPT).name,
    "sovits_filename": Path(BEST_SOVITS).name,
    "ref_filename": Path(REF_AUDIO_PATH).name,
    "prompt_text": REF_PROMPT_TEXT, "prompt_lang": "zh",
}
with zipfile.ZipFile(bundle_zip, "w", zipfile.ZIP_DEFLATED) as zf:
    zf.write(BEST_GPT, arcname=f"weights/{Path(BEST_GPT).name}")
    zf.write(BEST_SOVITS, arcname=f"weights/{Path(BEST_SOVITS).name}")
    zf.write(REF_AUDIO_PATH, arcname=f"refs/{Path(REF_AUDIO_PATH).name}")
    for extra_ref in sorted(Path("/content/cks_data/refs").glob("*.wav")):
        if str(extra_ref) != REF_AUDIO_PATH:
            zf.write(extra_ref, arcname=f"refs/{extra_ref.name}")
    zf.writestr("meta.json", json.dumps(meta, ensure_ascii=False, indent=2))

size_mb = os.path.getsize(bundle_zip) / (1024 * 1024)
print(f"\n📦 专属微调权重包已生成: {bundle_zip} ({size_mb:.1f} MB，后续可用于本地 RTX 显卡离线部署)")
if state.get("mount_drive") and state.get("drive_save_dir"):
    drive_dst = os.path.join(state["drive_save_dir"], Path(bundle_zip).name)
    shutil.copy(bundle_zip, drive_dst)
    print(f"💾 已备份到 Google Drive: {drive_dst}")

if AUTO_DOWNLOAD_WEIGHTS:
    files.download(bundle_zip)"""
        ),
        code_cell(
            r"""# @title 6. 🌍【一键开麦】启动云端实时变声网关 + Cloudflare 免费公网 HTTPS 隧道（手机 / 网吧 / 微信 / 游戏直连！）
import subprocess, sys, os, json, time
from pathlib import Path

# 本单元会开启临时公网入口，口令由网关随机生成。停止使用后请断开运行时。
# 分享笔记本前请清除输出，勿公开链接、口令或样音。
ASR_BACKEND = "sensevoice"  # @param ["sensevoice", "whisper"]

# 1) 清理旧进程防止重跑时端口冲突 (Errno 98 / Cloudflare Error 1033)
subprocess.run(["pkill", "-9", "-f", "api_v2|colab_realtime_gateway|cloudflared"], check=False)
time.sleep(1)

# 2) 预热 HuggingFace SenseVoiceSmall，避免首句语音识别超时
if ASR_BACKEND == "sensevoice":
    from funasr import AutoModel
    _m = AutoModel(model="FunAudioLLM/SenseVoiceSmall", hub="hf", device="cuda:0", disable_update=True)
    del _m

state = json.loads(Path("/content/cks_data/state.json").read_text(encoding="utf-8"))
candidates = [
    Path("/content/cks_data/kit/colab/colab_realtime_gateway.py"),
    Path("/content/voice_kit/colab/colab_realtime_gateway.py"),
]
gateway_script = next((str(p) for p in candidates if p.exists()), "")
assert gateway_script, "❌ 未找到 colab_realtime_gateway.py，请先运行 Cell 1 克隆工具包！"

if "resolve_access_token" not in Path(gateway_script).read_text(encoding="utf-8"):
    raise RuntimeError("上传包中的网关版本过旧。请更新本仓库或直接通过 Cell 2 上传音频文件运行。")

cmd = [
    sys.executable,
    "-u",
    gateway_script,
    "--gptsovits-dir", "/content/GPT-SoVITS",
    "--gpt-weights", state["best_gpt"],
    "--sovits-weights", state["best_sovits"],
    "--ref-audio", state["ref_audio_path"],
    "--prompt-text", state["ref_prompt_text"],
    "--voice-name", state.get("exp_name", "AI 定制声线"),
    "--version", state["version"],
    "--asr", ASR_BACKEND,
    "--port", "8765",
    "--api-port", "9880",
    "--tunnel",
]
print("🚀 正在启动云端实时变声网关（约 20 秒输出公网 HTTPS 链接与随机口令，运行期间请勿关闭本页面）...")
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in proc.stdout:
    print(line, end="", flush=True)"""
        ),
    ]

    return {
        "nbformat": 4,
        "nbformat_minor": 0,
        "metadata": {
            "colab": {"provenance": [], "gpuType": "L4", "private_outputs": True},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "accelerator": "GPU",
        },
        "cells": cells,
    }


def main() -> None:
    colab_dir = Path(__file__).resolve().parent
    nb = build_notebook()
    raw = json.dumps(nb, ensure_ascii=False, indent=2)
    json.loads(raw)

    canonical_path = colab_dir / "CKS_GPT_SoVITS_Colab_AllInOne.ipynb"
    canonical_path.write_text(raw, encoding="utf-8")
    print(f"Generated canonical notebook: {canonical_path} ({canonical_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
