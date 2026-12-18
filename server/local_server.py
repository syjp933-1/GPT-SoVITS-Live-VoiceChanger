"""
local_server.py — Local NVIDIA GPU Inference Server (or Offline Mock Testing Server).
Redirects HuggingFace/ModelScope/PyTorch caches into runtime_root/cache, loads
cks_finetuned_weights.zip, boots GPT-SoVITS api_v2.py, and launches the Gateway.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import zipfile
from pathlib import Path
from typing import Optional

import uvicorn

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from colab.colab_realtime_gateway import (
    start_api_v2_subprocess,
    start_cloudflared_tunnel,
    write_custom_tts_infer_yaml,
)
from server.gateway_core import GatewayConfig, create_gateway_app, resolve_access_token


DEFAULT_RUNTIME_ROOT = Path(os.environ.get("CKS_RUNTIME_ROOT", r"D:\cks-gptsovits-runtime"))


def setup_runtime_env(runtime_root: Path) -> None:
    cache = runtime_root / "cache"
    tools = runtime_root / "tools"
    for d in (cache, tools, cache / "huggingface", cache / "modelscope", cache / "torch"):
        d.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(cache / "huggingface")
    os.environ["MODELSCOPE_CACHE"] = str(cache / "modelscope")
    os.environ["TORCH_HOME"] = str(cache / "torch")
    os.environ["PATH"] = str(tools) + os.pathsep + os.environ.get("PATH", "")


def unpack_weights_zip(zip_path: Path, weights_dir: Path) -> dict:
    weights_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(weights_dir)
    meta_path = weights_dir / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"meta.json missing inside {zip_path}")
    return json.loads(meta_path.read_text(encoding="utf-8"))


def discover_weights(weights_dir: Path) -> tuple[str, str, str, str, str, str]:
    meta_path = weights_dir / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"未找到微调权重描述文件 {meta_path}。\n"
            f"请先在 Colab 运行微调并下载 *_finetuned_weights.zip，传入 --weights-zip 解压！"
        )
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    gpt = weights_dir / "weights" / meta["gpt_filename"]
    sovits = weights_dir / "weights" / meta["sovits_filename"]
    ref = weights_dir / "refs" / meta["ref_filename"]
    for p in (gpt, sovits, ref):
        if not p.exists():
            raise FileNotFoundError(f"缺少权重或参考文件: {p}")
    voice_name = str(meta.get("voice_name") or meta.get("exp_name") or "AI 定制声线")
    return (
        str(gpt),
        str(sovits),
        str(ref),
        meta["prompt_text"],
        meta.get("version", "v2ProPlus"),
        voice_name,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Local NVIDIA GPU ASR + GPT-SoVITS Server")
    parser.add_argument("--runtime-root", default=str(DEFAULT_RUNTIME_ROOT))
    parser.add_argument("--weights-zip", default="", help="Optional path to cks_finetuned_weights.zip to unpack")
    parser.add_argument("--asr", default="sensevoice", choices=["sensevoice", "whisper", "mock"])
    parser.add_argument("--host", default="127.0.0.1", help="Bind address, defaults to this computer only")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--api-port", type=int, default=9880)
    parser.add_argument("--token", default="", help="Optional 16+ character secret (default: randomly generated)")
    parser.add_argument("--tunnel", action="store_true", help="Expose via cloudflared quick tunnel for 网吧")
    parser.add_argument("--mock", action="store_true", help="Run offline mock ASR+TTS server for local pipeline tests")
    args = parser.parse_args()
    try:
        access_token = resolve_access_token(args.token)
    except ValueError as exc:
        parser.error(str(exc))
    if not args.token.strip():
        print(f"访问口令（仅本次启动有效，请勿分享日志）: {access_token}", flush=True)

    runtime_root = Path(args.runtime_root)
    setup_runtime_env(runtime_root)

    if args.mock:
        cfg = GatewayConfig(
            asr_backend="mock",
            tts_backend="mock",
            model_version="v2ProPlus-mock",
            auth_token=access_token,
            ref_audio_path="mock_cks_ref.wav",
            prompt_text="全国军民同胞们，今天我们胜利了。",
        )
        print(f"[LocalServer] 启动 MOCK 全链路测试服务器 http://127.0.0.1:{args.port}")
        uvicorn.run(create_gateway_app(cfg), host="127.0.0.1", port=args.port, log_level="info")
        return

    weights_dir = runtime_root / "cks_weights"
    if args.weights_zip:
        zp = Path(args.weights_zip)
        if not zp.exists():
            raise FileNotFoundError(zp)
        unpack_weights_zip(zp, weights_dir)
        print(f"[LocalServer] 已解压权重包至: {weights_dir}")

    gpt_ckpt, sovits_pth, ref_wav, prompt_text, version, voice_name = discover_weights(weights_dir)
    gsv_dir = runtime_root / "GPT-SoVITS"
    venv_py = runtime_root / "venv" / "Scripts" / "python.exe"
    py_exec = str(venv_py) if venv_py.exists() else sys.executable

    api_proc = None
    tunnel_proc = None
    try:
        yaml_path = write_custom_tts_infer_yaml(gsv_dir, gpt_ckpt, sovits_pth, version=version)
        api_proc = start_api_v2_subprocess(gsv_dir, yaml_path, python_exec=py_exec, api_port=args.api_port)

        cfg = GatewayConfig(
            gptsovits_api_url=f"http://127.0.0.1:{args.api_port}",
            ref_audio_path=ref_wav,
            prompt_text=prompt_text,
            model_version=version,
            voice_name=voice_name,
            asr_backend=args.asr,
            tts_backend="gptsovits",
            auth_token=access_token,
        )
        app = create_gateway_app(cfg)

        if args.tunnel:
            tunnel_proc, pub_url = start_cloudflared_tunnel(args.port)
            if pub_url:
                print("=" * 68, flush=True)
                print(f"🌍 本机 GPU 服务已通过公网隧道暴露（可在网吧/异地使用）:", flush=True)
                print(f"   网页版 URL : {pub_url}", flush=True)
                print(f"   客户端地址 : {pub_url}", flush=True)
                print("=" * 68, flush=True)

        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    finally:
        for p in (tunnel_proc, api_proc):
            if p is not None:
                try:
                    p.terminate()
                except Exception:
                    pass


if __name__ == "__main__":
    main()
