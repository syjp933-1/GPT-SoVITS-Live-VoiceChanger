"""
colab_realtime_gateway.py — Launch GPT-SoVITS api_v2.py + Real-Time ASR/TTS Gateway
(+ optional Cloudflare Quick Tunnel for instant 网吧 browser & portable client access).
Works both on Google Colab GPU and Linux/Windows GPU servers.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

import requests
import uvicorn
import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from server.gateway_core import GatewayConfig, create_gateway_app, resolve_access_token


def write_custom_tts_infer_yaml(
    gptsovits_root: Path,
    gpt_ckpt_path: str,
    sovits_pth_path: str,
    version: str = "v2ProPlus",
    out_yaml_path: Optional[Path] = None,
) -> Path:
    if out_yaml_path is None:
        out_yaml_path = gptsovits_root / "GPT_SoVITS" / "configs" / "cks_tts_infer.yaml"

    device = "cuda"
    is_half = True
    try:
        import torch

        if not torch.cuda.is_available():
            device = "cpu"
            is_half = False
    except Exception:
        device = "cpu"
        is_half = False

    cfg = {
        "custom": {
            "bert_base_path": str(gptsovits_root / "GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large"),
            "cnhuhbert_base_path": str(gptsovits_root / "GPT_SoVITS/pretrained_models/chinese-hubert-base"),
            "device": device,
            "is_half": is_half,
            "t2s_weights_path": str(gpt_ckpt_path),
            "vits_weights_path": str(sovits_pth_path),
            "version": version,
        }
    }
    out_yaml_path.parent.mkdir(parents=True, exist_ok=True)
    out_yaml_path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return out_yaml_path


def start_api_v2_subprocess(
    gptsovits_root: Path,
    tts_yaml_path: Path,
    python_exec: str = sys.executable,
    api_port: int = 9880,
) -> subprocess.Popen:
    env = os.environ.copy()
    sep = ";" if os.name == "nt" else ":"
    paths = [
        str(gptsovits_root),
        str(gptsovits_root / "GPT_SoVITS"),
        str(gptsovits_root / "GPT_SoVITS" / "BigVGAN"),
        str(gptsovits_root / "GPT_SoVITS" / "eres2net"),
        str(gptsovits_root / "tools"),
        str(gptsovits_root / "tools" / "asr"),
    ]
    env["PYTHONPATH"] = sep.join(paths) + (sep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["is_half"] = "True"
    cmd = [
        python_exec,
        "-s",
        str(gptsovits_root / "api_v2.py"),
        "-a",
        "127.0.0.1",
        "-p",
        str(api_port),
        "-c",
        str(tts_yaml_path),
    ]
    proc = subprocess.Popen(cmd, cwd=str(gptsovits_root), env=env)

    # Wait up to 90s for api_v2 to come online
    deadline = time.time() + 90.0
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"api_v2.py exited early with code {proc.returncode}")
        try:
            r = requests.get(f"http://127.0.0.1:{api_port}/docs", timeout=1.5)
            if r.status_code < 500:
                print(f"[Gateway] api_v2.py ready on 127.0.0.1:{api_port}")
                return proc
        except Exception:
            pass
        time.sleep(1.0)
    raise TimeoutError("Timed out waiting for GPT-SoVITS api_v2.py to start")


def start_cloudflared_tunnel(local_port: int = 8765) -> tuple[Optional[subprocess.Popen], Optional[str]]:
    exe = shutil.which("cloudflared")
    if not exe:
        return None, None
    proc = subprocess.Popen(
        [exe, "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{local_port}"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    public_url = None
    deadline = time.time() + 25.0
    pat = re.compile(r"https://[a-zA-Z0-9.-]+\.trycloudflare\.com")
    while time.time() < deadline and proc.stdout is not None:
        line = proc.stdout.readline()
        if not line:
            if proc.poll() is not None:
                break
            time.sleep(0.2)
            continue
        m = pat.search(line)
        if m:
            public_url = m.group(0)
            break
    return proc, public_url


def main() -> None:
    parser = argparse.ArgumentParser(description="Start ASR + GPT-SoVITS Real-Time Voice & Accent Gateway")
    parser.add_argument("--gptsovits-dir", required=True, help="Path to GPT-SoVITS repository")
    parser.add_argument("--gpt-weights", required=True, help="Fine-tuned GPT .ckpt path")
    parser.add_argument("--sovits-weights", required=True, help="Fine-tuned SoVITS .pth path")
    parser.add_argument("--ref-audio", required=True, help="Reference voice .wav path")
    parser.add_argument("--prompt-text", required=True, help="Exact transcript of ref audio")
    parser.add_argument("--voice-name", default="AI 定制声线", help="Display name shown in the Web UI")
    parser.add_argument("--version", default="v2ProPlus", help="Model version (v2ProPlus / v2Pro / v2)")
    parser.add_argument("--asr", default="sensevoice", choices=["sensevoice", "whisper", "mock"])
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--api-port", type=int, default=9880)
    parser.add_argument("--token", default="", help="Optional 16+ character secret (default: randomly generated)")
    parser.add_argument("--tunnel", action="store_true", help="Launch cloudflared quick tunnel")
    parser.add_argument("--skip-api-boot", action="store_true", help="Assume api_v2.py is already running")
    args = parser.parse_args()
    try:
        access_token = resolve_access_token(args.token)
    except ValueError as exc:
        parser.error(str(exc))
    if not args.token.strip():
        print(f"访问口令（仅本次启动有效，请勿分享日志）: {access_token}", flush=True)

    gsv_dir = Path(args.gptsovits_dir).resolve()
    api_proc = None
    tunnel_proc = None

    try:
        if not args.skip_api_boot:
            yaml_path = write_custom_tts_infer_yaml(
                gsv_dir, args.gpt_weights, args.sovits_weights, version=args.version
            )
            api_proc = start_api_v2_subprocess(gsv_dir, yaml_path, api_port=args.api_port)

        cfg = GatewayConfig(
            gptsovits_api_url=f"http://127.0.0.1:{args.api_port}",
            ref_audio_path=str(Path(args.ref_audio).resolve()),
            prompt_text=args.prompt_text,
            model_version=args.version,
            asr_backend=args.asr,
            tts_backend="gptsovits",
            auth_token=access_token,
            voice_name=args.voice_name,
        )
        app = create_gateway_app(cfg)

        if args.tunnel:
            tunnel_proc, pub_url = start_cloudflared_tunnel(args.port)
            if pub_url:
                print("=" * 68, flush=True)
                print("🌍 公网访问地址 (网吧浏览器/手机/客户端均可直接连接):", flush=True)
                print(f"   网页版 URL : {pub_url}", flush=True)
                print(f"   客户端地址 : {pub_url}", flush=True)
                print("=" * 68, flush=True)
            else:
                print("[Gateway] 未检测到 cloudflared 公网链接，仅监听本地端口。", flush=True)

        uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="info")
    finally:
        for p in (tunnel_proc, api_proc):
            if p is not None:
                try:
                    p.terminate()
                except Exception:
                    pass


if __name__ == "__main__":
    main()
