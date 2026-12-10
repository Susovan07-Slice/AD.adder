"""Phase 0 environment and dependency compatibility verification script for AD.ADDER."""

from __future__ import annotations

import importlib
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


REQUIRED_MODULES = [
    "torch",
    "torchvision",
    "torchaudio",
    "cv2",
    "scenedetect",
    "faster_whisper",
    "librosa",
    "open_clip",
    "transformers",
    "sentence_transformers",
    "xgboost",
    "sklearn",
    "fastapi",
    "uvicorn",
    "streamlit",
    "mlflow",
    "pydantic",
    "yaml",
    "dotenv",
    "google.genai",
    "pytest",
]


def _find_binary(name: str) -> str | None:
    """Locate a CLI binary on PATH or in WinGet Links."""
    found = shutil.which(name)
    if found:
        return found
    local_app_data = os.getenv("LOCALAPPDATA")
    if local_app_data:
        winget_candidate = Path(local_app_data) / "Microsoft" / "WinGet" / "Links" / f"{name}.exe"
        if winget_candidate.exists():
            return str(winget_candidate)
    return None


def check_ffmpeg() -> dict[str, Any]:
    """Check whether ffmpeg and ffprobe executables are available."""
    ffmpeg_path = _find_binary("ffmpeg")
    ffprobe_path = _find_binary("ffprobe")

    if not ffmpeg_path:
        try:
            import imageio_ffmpeg  # type: ignore

            ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            ffmpeg_path = None

    version_line = None
    if ffmpeg_path:
        try:
            proc = subprocess.run(
                [ffmpeg_path, "-version"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout:
                version_line = proc.stdout.splitlines()[0].strip()
        except Exception as exc:
            version_line = f"error: {exc}"

    return {
        "ffmpeg_available": bool(ffmpeg_path),
        "ffmpeg_path": ffmpeg_path,
        "ffprobe_available": bool(ffprobe_path),
        "ffprobe_path": ffprobe_path,
        "version": version_line,
    }


def check_torch_and_gpu() -> dict[str, Any]:
    """Inspect PyTorch version, CUDA availability, GPU VRAM, and CPU fallback."""
    info: dict[str, Any] = {
        "torch_version": None,
        "cuda_available": False,
        "cuda_version": None,
        "device_count": 0,
        "gpus": [],
        "fp16_autocast_supported": False,
        "cpu_fallback_ready": False,
    }
    try:
        import torch

        info["torch_version"] = torch.__version__
        info["cuda_version"] = torch.version.cuda
        info["cuda_available"] = bool(torch.cuda.is_available())
        # Verify CPU tensor execution
        cpu_tensor = torch.ones((2, 2), device="cpu")
        info["cpu_fallback_ready"] = bool((cpu_tensor + cpu_tensor).sum().item() == 8.0)

        if info["cuda_available"]:
            count = torch.cuda.device_count()
            info["device_count"] = count
            gpus = []
            for idx in range(count):
                props = torch.cuda.get_device_properties(idx)
                gpus.append(
                    {
                        "index": idx,
                        "name": props.name,
                        "total_vram_gb": round(props.total_memory / (1024**3), 2),
                        "compute_capability": f"{props.major}.{props.minor}",
                    }
                )
            info["gpus"] = gpus
            gpu_tensor = torch.ones((2, 2), device="cuda", dtype=torch.float16)
            info["fp16_autocast_supported"] = bool((gpu_tensor @ gpu_tensor).sum().item() == 8.0)
    except Exception as exc:
        info["error"] = str(exc)
    return info


def check_modules(modules: list[str]) -> dict[str, dict[str, Any]]:
    """Attempt importing each required module and capture version or error."""
    results: dict[str, dict[str, Any]] = {}
    for mod_name in modules:
        try:
            mod = importlib.import_module(mod_name)
            version = getattr(mod, "__version__", "installed")
            results[mod_name] = {"ok": True, "version": str(version)}
        except Exception as exc:
            results[mod_name] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    return results


def check_env_vars(project_root: Path) -> dict[str, Any]:
    """Check presence of .env and expected keys without exposing secret values."""
    env_path = project_root / ".env"
    if env_path.exists():
        try:
            from dotenv import load_dotenv

            load_dotenv(env_path, override=False)
        except Exception:
            pass

    return {
        "dotenv_file_exists": env_path.exists(),
        "GEMINI_API_KEY_set": bool(os.getenv("GEMINI_API_KEY")),
        "CLOUDFLARE_API_TOKEN_set": bool(os.getenv("CLOUDFLARE_API_TOKEN")),
        "AD_ADDER_ENABLE_GEMINI": os.getenv("AD_ADDER_ENABLE_GEMINI", "false"),
        "AD_ADDER_DEVICE": os.getenv("AD_ADDER_DEVICE", "auto"),
    }


def main() -> int:
    """Run all Phase 0 compatibility checks and emit structured JSON."""
    project_root = Path(__file__).resolve().parent.parent
    report = {
        "python": {
            "version": sys.version.split()[0],
            "executable": sys.executable,
            "platform": platform.platform(),
        },
        "ffmpeg": check_ffmpeg(),
        "torch_gpu": check_torch_and_gpu(),
        "env": check_env_vars(project_root),
        "modules": check_modules(REQUIRED_MODULES),
    }

    print(json.dumps(report, indent=2))

    missing_modules = [name for name, res in report["modules"].items() if not res["ok"]]
    if missing_modules or not report["ffmpeg"]["ffmpeg_available"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

