@echo off
chcp 65001 >nul
setlocal
set "PROJ_DIR=%~dp0.."

set "CLIENT_PY=python"
if exist "D:\cks-gptsovits-runtime\client_venv\Scripts\python.exe" set "CLIENT_PY=D:\cks-gptsovits-runtime\client_venv\Scripts\python.exe"
if exist "%PROJ_DIR%\.venv\Scripts\python.exe" set "CLIENT_PY=%PROJ_DIR%\.venv\Scripts\python.exe"
if defined CKS_RUNTIME_ROOT if exist "%CKS_RUNTIME_ROOT%\client_venv\Scripts\python.exe" set "CLIENT_PY=%CKS_RUNTIME_ROOT%\client_venv\Scripts\python.exe"

"%CLIENT_PY%" "%~dp0cks_voice_client.py"
if errorlevel 1 pause
