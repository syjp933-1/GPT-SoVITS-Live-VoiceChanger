@echo off
chcp 65001 >nul
setlocal
if not defined CKS_RUNTIME_ROOT set "CKS_RUNTIME_ROOT=D:\cks-gptsovits-runtime"
set "RUNTIME=%CKS_RUNTIME_ROOT%"
set "VENV_PY=%RUNTIME%\venv\Scripts\python.exe"

if not exist "%VENV_PY%" (
    echo [ERROR] 未检测到 %VENV_PY%
    echo 请先在 PowerShell 运行 server\local_gptsovits_setup.ps1 完成本地 NVIDIA GPU 环境安装。
    pause
    exit /b 1
)

echo ========================================================
echo   启动本地 NVIDIA GPU 服务端 (SenseVoice ASR + GPT-SoVITS)
echo ========================================================
"%VENV_PY%" "%~dp0local_server.py" --runtime-root "%RUNTIME%" --asr sensevoice --port 8765 %*
if errorlevel 1 pause
