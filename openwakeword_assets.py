"""Download the ONNX assets required by OpenWakeWord 0.6.0.

Turbo Voice uses ONNX Runtime, so it does not need tflite-runtime.
"""

import os
from pathlib import Path

import requests
import openwakeword


BASE_DIR = Path(__file__).resolve().parent
ASSET_DIR = BASE_DIR / "models" / "openwakeword"


def _download(url: str, destination: Path) -> None:
    if destination.is_file() and destination.stat().st_size > 0:
        return

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".part")

    try:
        with requests.get(url, stream=True, timeout=(15, 180)) as response:
            response.raise_for_status()
            with temporary.open("wb") as output:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        output.write(chunk)

        if not temporary.is_file() or temporary.stat().st_size == 0:
            raise RuntimeError(f"Downloaded model is empty: {url}")

        os.replace(temporary, destination)
        print(f"[OpenWakeWord] Downloaded {destination.name}")

    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def ensure_openwakeword_assets() -> dict[str, Path]:
    """Ensure ONNX feature-extraction and Silero VAD models are available."""
    assets: dict[str, Path] = {}

    for name, model_info in openwakeword.FEATURE_MODELS.items():
        source_url = model_info["download_url"]
        onnx_url = source_url.rsplit(".", 1)[0] + ".onnx"
        filename = source_url.rsplit("/", 1)[-1].rsplit(".", 1)[0] + ".onnx"
        destination = ASSET_DIR / filename

        _download(onnx_url, destination)
        assets[name] = destination

    for name, model_info in openwakeword.VAD_MODELS.items():
        url = model_info["download_url"]
        filename = url.rsplit("/", 1)[-1]
        destination = ASSET_DIR / filename

        _download(url, destination)
        assets[name] = destination

    return assets
