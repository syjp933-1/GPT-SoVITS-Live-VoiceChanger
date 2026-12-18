"""
build_netbar_portable.py — Package an ultra-lightweight portable client bundle
(< 500 KB source zip, easily transferable via chat apps!) containing:
  - client/cks_voice_client.py, audio_io.py, vad_engine.py, launch_client.bat
  - client/install_vbcable_admin.bat (optional local VBCABLE_Setup_x64.exe via --vbcable)
  - requirements_client.txt, LICENSE & usage guide
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path


PROJ_ROOT = Path(__file__).resolve().parent.parent


def build_portable_zip(out_dir: Path | None = None, vbcable_exe: Path | None = None) -> Path:
    if out_dir is None:
        out_dir = PROJ_ROOT / "dist"
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / "CKS_Voice_Client_Portable.zip"

    readme_portable = """============================================================
  ASR + GPT-SoVITS 实时语音转换器 — 轻量便携客户端
============================================================

【方式一：0 安装网页直连（推荐网吧/异地使用）】
1. 在 Colab 或家用独显主机开启公网隧道，分别复制 HTTPS 地址和本次启动的访问口令。
2. 在浏览器中打开地址，在访问令牌框单独填入口令，点击【刷新连接】。
3. 点击【开启自动说话模式】并授权麦克风，说完停顿约 1 秒即可自动转换播报。
请勿将口令拼入网址或分享含口令的截图。在公用电脑上用完请关闭网页并停止服务。

【方式二：轻量桌面客户端 + 微信/游戏虚拟麦】
1. 安装轻量客户端依赖（仅需 Python 3.10+，无需 GPU）：
   pip install -r requirements_client.txt
2. 双击 client\\launch_client.bat 启动客户端，分别填写服务地址和本次访问口令。客户端不保存口令。
3. 如需接入微信/游戏语音：安装官方免费虚拟声卡 VB-Cable (https://vb-audio.com/Cable/)，
   在客户端勾选【虚拟麦输出 -> CABLE Input】，并在 Windows 声音输入/游戏麦克风中选择【CABLE Output】。
"""

    files_to_pack = [
        ("client/__init__.py", PROJ_ROOT / "client" / "__init__.py"),
        ("client/audio_io.py", PROJ_ROOT / "client" / "audio_io.py"),
        ("client/vad_engine.py", PROJ_ROOT / "client" / "vad_engine.py"),
        ("client/cks_voice_client.py", PROJ_ROOT / "client" / "cks_voice_client.py"),
        ("client/launch_client.bat", PROJ_ROOT / "client" / "launch_client.bat"),
        ("client/install_vbcable_admin.bat", PROJ_ROOT / "client" / "install_vbcable_admin.bat"),
        ("requirements_client.txt", PROJ_ROOT / "requirements_client.txt"),
        ("LICENSE", PROJ_ROOT / "LICENSE"),
    ]

    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for arc, src in files_to_pack:
            zf.write(src, arcname=arc)
        if vbcable_exe is not None and vbcable_exe.exists():
            zf.write(vbcable_exe, arcname="client/VBCABLE_Setup_x64.exe")
        zf.writestr("USAGE.txt", readme_portable)

    return zip_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build lightweight portable client bundle.")
    parser.add_argument("--out", default="", help="Optional output directory.")
    parser.add_argument("--vbcable", default="", help="Optional local path to VBCABLE_Setup_x64.exe (not redistributed by default).")
    args = parser.parse_args()
    out_dir = Path(args.out) if args.out else None
    vb = Path(args.vbcable) if args.vbcable else None
    zp = build_portable_zip(out_dir=out_dir, vbcable_exe=vb)
    print(f"Built portable bundle: {zp} ({zp.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
