@echo off
chcp 65001 >nul
setlocal
set "LOCAL_SETUP=%~dp0VBCABLE_Setup_x64.exe"

if exist "%LOCAL_SETUP%" (
    echo 正在请求管理员权限启动 VB-Cable 安装程序: %LOCAL_SETUP%
    powershell -NoProfile -Command "Start-Process -FilePath '%LOCAL_SETUP%' -Verb RunAs"
    echo 安装完成后，请在客户端点击【刷新设备】即可看到 CABLE Input 虚拟麦克风！
    pause
    exit /b 0
)

echo [提示] 未在 client 目录下找到 VBCABLE_Setup_x64.exe。
echo 请从官方页面免费下载并解压后，右键以管理员身份运行 VBCABLE_Setup_x64.exe：
echo   https://vb-audio.com/Cable/
echo.
set /p OPEN_URL=是否立即在浏览器打开 VB-Cable 官方下载页？(Y/N): 
if /i "%OPEN_URL%"=="Y" start "" "https://vb-audio.com/Cable/"
pause
