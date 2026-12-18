<#
.SYNOPSIS
Install GPT-SoVITS (v2ProPlus) + PyTorch CUDA 12.8 (supports RTX 50-series Blackwell sm_120
and RTX 30/40 series) + FunASR SenseVoiceSmall into a configurable runtime directory
(default: D:\cks-gptsovits-runtime, keeping C:\ drive clean!).
#>

param(
    [string]$RuntimeRoot = "D:\cks-gptsovits-runtime",
    [string]$PythonExe = "",
    [string]$CudaIndex = "cu128",
    [switch]$UseHFMirror
)

$ErrorActionPreference = "Stop"

Write-Host "=== GPT-SoVITS v2ProPlus + FunASR 本地 NVIDIA GPU 服务端一键安装器 ===" -ForegroundColor Cyan
Write-Host "目标运行目录: $RuntimeRoot (所有模型与缓存均隔离在该目录，不占系统盘)" -ForegroundColor Green

$DriveLetter = $RuntimeRoot.Substring(0, 1)
$Drive = Get-PSDrive -Name $DriveLetter
$FreeGB = [math]::Round($Drive.Free / 1GB, 2)
if ($FreeGB -lt 15) {
    throw "目标盘 ${DriveLetter}: 可用空间仅 ${FreeGB} GB，建议至少预留 15 GB。"
}
Write-Host "检测到 ${DriveLetter}: 盘可用空间: $FreeGB GB"

# Auto-detect Python 3.10 / 3.11 (recommended for GPT-SoVITS) if not passed explicitly
if (-not $PythonExe) {
    if (Get-Command py -ErrorAction SilentlyContinue) {
        foreach ($ver in @("-3.10", "-3.11")) {
            $cand = (& py $ver -c "import sys; print(sys.executable)" 2>$null)
            if ($LASTEXITCODE -eq 0 -and $cand -and (Test-Path $cand.Trim())) {
                $PythonExe = $cand.Trim()
                break
            }
        }
    }
    if (-not $PythonExe -and (Get-Command python -ErrorAction SilentlyContinue)) {
        $PythonExe = (Get-Command python).Source
    }
}
if (-not $PythonExe -or -not (Test-Path $PythonExe)) {
    throw "未找到 Python 解释器（推荐 Python 3.10/3.11 64-bit），请先安装并通过 -PythonExe 指定路径。"
}
Write-Host "使用 Python: $PythonExe" -ForegroundColor Green

$RepoDir = Join-Path $RuntimeRoot "GPT-SoVITS"
$VenvDir = Join-Path $RuntimeRoot "venv"
$CacheDir = Join-Path $RuntimeRoot "cache"
$ToolsDir = Join-Path $RuntimeRoot "tools"
$WeightsDir = Join-Path $RuntimeRoot "cks_weights"

New-Item -ItemType Directory -Force -Path $RuntimeRoot, $CacheDir, $ToolsDir, $WeightsDir | Out-Null

# Redirect all heavy caches to RuntimeRoot\cache
$env:HF_HOME = Join-Path $CacheDir "huggingface"
$env:MODELSCOPE_CACHE = Join-Path $CacheDir "modelscope"
$env:TORCH_HOME = Join-Path $CacheDir "torch"
$env:PIP_CACHE_DIR = Join-Path $CacheDir "pip"
$env:TEMP = Join-Path $CacheDir "tmp"
$env:TMP = $env:TEMP
New-Item -ItemType Directory -Force -Path $env:HF_HOME, $env:MODELSCOPE_CACHE, $env:TORCH_HOME, $env:PIP_CACHE_DIR, $env:TEMP | Out-Null

if (-not (Test-Path $RepoDir)) {
    Write-Host "[1/6] 克隆 RVC-Boss/GPT-SoVITS 主线仓库..." -ForegroundColor Yellow
    git clone --depth 1 https://github.com/RVC-Boss/GPT-SoVITS.git $RepoDir
} else {
    Write-Host "[1/6] GPT-SoVITS 仓库已存在，跳过克隆。" -ForegroundColor Green
}

if (-not (Test-Path (Join-Path $VenvDir "Scripts\python.exe"))) {
    Write-Host "[2/6] 创建独立虚拟环境: $VenvDir ..." -ForegroundColor Yellow
    & $PythonExe -m venv $VenvDir
}
$VenvPy = Join-Path $VenvDir "Scripts\python.exe"
& $VenvPy -m pip install --upgrade pip wheel setuptools

Write-Host "[3/6] 安装 PyTorch ($CudaIndex, 原生支持 RTX 50 系列 Blackwell sm_120 及 RTX 30/40)..." -ForegroundColor Yellow
& $VenvPy -m pip install torch torchaudio --index-url "https://download.pytorch.org/whl/$CudaIndex"
& $VenvPy -c "import torch; print('CUDA ok:', torch.cuda.is_available(), '| Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU', '| Cap:', torch.cuda.get_device_capability(0) if torch.cuda.is_available() else 'n/a')"

Write-Host "[4/6] 安装 GPT-SoVITS 中文核心依赖与 FunASR / FastAPI 网关依赖..." -ForegroundColor Yellow
Push-Location $RepoDir
& $VenvPy -m pip install -r extra-req.txt --no-deps
$SkipKeys = @("--no-binary=opencc", "python_mecab_ko", "opencc", "jieba_fast", "pyopenjtalk", "g2pk2", "ko_pron", "tojyutping", "gradio", "torchaudio", "fastapi[standard]")
$CleanReqs = Get-Content "requirements.txt" | Where-Object {
    $line = $_.Trim()
    if (-not $line -or $line.StartsWith("#")) { return $false }
    $low = $line.ToLower()
    foreach ($k in $SkipKeys) { if ($low.Contains($k)) { return $false } }
    return $true
}
$CleanReqs | Set-Content -Encoding UTF8 "requirements_win_zh.txt"
& $VenvPy -m pip install --prefer-binary -r requirements_win_zh.txt
& $VenvPy -m pip install fastapi uvicorn python-multipart requests pyyaml soundfile sounddevice resampy opencc-python-reimplemented

& $VenvPy -m pip install jieba_fast
if ($LASTEXITCODE -ne 0) {
    & $VenvPy -m pip install jieba
    New-Item -ItemType Directory -Force -Path (Join-Path $RepoDir "jieba_fast") | Out-Null
    "from jieba import *`nimport jieba.posseg as posseg" | Set-Content -Encoding UTF8 (Join-Path $RepoDir "jieba_fast\__init__.py")
    "from jieba.posseg import *" | Set-Content -Encoding UTF8 (Join-Path $RepoDir "jieba_fast\posseg.py")
}
# Minimal gradio shim for tools/my_utils.py
if (-not (Test-Path (Join-Path $RepoDir "gradio.py"))) {
    "def Warning(msg, *a, **kw): print('[WARN]', msg)`ndef Info(msg, *a, **kw): print('[INFO]', msg)`ndef Error(msg, *a, **kw): raise RuntimeError(str(msg))" | Set-Content -Encoding UTF8 (Join-Path $RepoDir "gradio.py")
}
Pop-Location

Write-Host "[5/6] 准备 ffmpeg 与 cloudflared 公网隧道工具..." -ForegroundColor Yellow
$TargetFFmpeg = Join-Path $ToolsDir "ffmpeg.exe"
if (-not (Test-Path $TargetFFmpeg)) {
    if (Get-Command ffmpeg -ErrorAction SilentlyContinue) {
        Write-Host "已检测到系统 PATH 中的 ffmpeg。" -ForegroundColor Green
    } else {
        Write-Host "通过 imageio-ffmpeg 安装轻量便携版 ffmpeg..." -ForegroundColor Yellow
        & $VenvPy -m pip install -q imageio-ffmpeg
        $FfSrc = & $VenvPy -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())"
        if ($FfSrc -and (Test-Path $FfSrc)) {
            Copy-Item $FfSrc $TargetFFmpeg -Force
        }
    }
}
$TargetCf = Join-Path $ToolsDir "cloudflared.exe"
if (-not (Test-Path $TargetCf)) {
    try {
        Invoke-WebRequest -Uri "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe" -OutFile $TargetCf -UseBasicParsing
    } catch {
        Write-Warning "cloudflared 下载失败（不影响本机离线使用，如需公网访问可稍后手动放入 $TargetCf）。"
    }
}

Write-Host "[6/6] 下载 GPT-SoVITS 底座模型与 G2PW 字典..." -ForegroundColor Yellow
$HFBase = if ($UseHFMirror) { "https://hf-mirror.com/XXXXRT/GPT-SoVITS-Pretrained/resolve/main" } else { "https://huggingface.co/XXXXRT/GPT-SoVITS-Pretrained/resolve/main" }
$PreDir = Join-Path $RepoDir "GPT_SoVITS\pretrained_models"
$G2PWDir = Join-Path $RepoDir "GPT_SoVITS\text\G2PWModel"

if (-not (Test-Path (Join-Path $PreDir "sv"))) {
    $PreZip = Join-Path $CacheDir "pretrained_models.zip"
    Invoke-WebRequest -Uri "$HFBase/pretrained_models.zip" -OutFile $PreZip -UseBasicParsing
    Expand-Archive -Path $PreZip -DestinationPath (Join-Path $RepoDir "GPT_SoVITS") -Force
    Remove-Item $PreZip -Force
}

if (-not (Test-Path $G2PWDir)) {
    $G2Zip = Join-Path $CacheDir "G2PWModel.zip"
    Invoke-WebRequest -Uri "$HFBase/G2PWModel.zip" -OutFile $G2Zip -UseBasicParsing
    Expand-Archive -Path $G2Zip -DestinationPath (Join-Path $RepoDir "GPT_SoVITS\text") -Force
    Remove-Item $G2Zip -Force
}

$NltkZip = Join-Path $CacheDir "nltk_data.zip"
if (-not (Test-Path (Join-Path $VenvDir "nltk_data"))) {
    Invoke-WebRequest -Uri "$HFBase/nltk_data.zip" -OutFile $NltkZip -UseBasicParsing
    Expand-Archive -Path $NltkZip -DestinationPath $VenvDir -Force
    Remove-Item $NltkZip -Force
}

Write-Host "✅ 本地 NVIDIA GPU 运行环境安装完成！" -ForegroundColor Green
Write-Host "下一步：将 Colab 训练下载的 cks_finetuned_weights.zip 传入 server\local_server.py --weights-zip 启动！" -ForegroundColor Cyan
