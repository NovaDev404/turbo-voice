from pathlib import Path
import os
import tempfile
import uuid
import threading

# Avoid expensive MIOpen solver benchmarking during every new convolution shape.
# FAST mode uses the find database when available and an immediate-mode fallback.
# Set this before importing Kokoro/PyTorch so MIOpen sees it during initialisation.
os.environ.setdefault("MIOPEN_FIND_MODE", "2")

import numpy as np
import soundfile as sf
from kokoro import KPipeline


OUTPUT_DIR = Path(tempfile.gettempdir()) / "turbo_voice_tts"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SAMPLE_RATE = 24000
VOICE_BLEND_NAME = "turbo_voice_heart_bella_70_30"
VOICE_BLEND = (
    ("af_heart", 0.70),
    ("af_bella", 0.30),
)

pipeline = None
loading_thread = None
loading_error = None

_state_lock = threading.Lock()
_synthesis_lock = threading.Lock()


def _load_model():
    """Load Kokoro, prepare the weighted voice, and warm up its inference path."""
    global pipeline, loading_error

    try:
        print("Loading Kokoro-82M TTS model...")
        loaded_pipeline = KPipeline(
            lang_code="a",
            repo_id="hexgrad/Kokoro-82M",
        )

        weighted_packs = []
        reference_shape = None

        for voice_name, weight in VOICE_BLEND:
            print(f"Loading Kokoro voice: {voice_name} ({weight:.0%})")
            voice_pack = loaded_pipeline.load_single_voice(voice_name)

            if reference_shape is None:
                reference_shape = voice_pack.shape
            elif voice_pack.shape != reference_shape:
                raise RuntimeError(
                    f"Kokoro voice pack shape mismatch for {voice_name}: "
                    f"expected {reference_shape}, got {voice_pack.shape}"
                )

            weighted_packs.append((voice_pack, weight))

        blended_voice = sum(
            voice_pack * weight
            for voice_pack, weight in weighted_packs
        ).contiguous()

        loaded_pipeline.voices[VOICE_BLEND_NAME] = blended_voice
        pipeline = loaded_pipeline

        print("Warming up Kokoro GPU inference...")
        with _synthesis_lock:
            for result in loaded_pipeline(
                "Turbo is ready.",
                voice=VOICE_BLEND_NAME,
                speed=1.0,
            ):
                if result.audio is not None:
                    result.audio.detach().cpu()

        print(
            "Kokoro-82M ready. Voice blend: "
            "70% af_heart / 30% af_bella. GPU warm-up complete."
        )

    except Exception as error:
        loading_error = error
        print(f"Kokoro TTS model loading failed: {error}")


def start():
    """Begin loading Kokoro in the background; safe to call more than once."""
    global loading_thread, loading_error

    with _state_lock:
        if pipeline is not None:
            return

        if loading_thread is not None and loading_thread.is_alive():
            return

        loading_error = None
        loading_thread = threading.Thread(
            target=_load_model,
            name="kokoro-tts-loader",
            daemon=True,
        )
        loading_thread.start()


def wait_until_ready():
    """Block until Kokoro is loaded and its inference path has been warmed up."""
    start()

    with _state_lock:
        thread = loading_thread

    if thread is not None:
        thread.join()

    if loading_error is not None:
        raise RuntimeError(
            f"Kokoro TTS model initialisation failed: {loading_error}"
        ) from loading_error

    if pipeline is None:
        raise RuntimeError("Kokoro TTS model is not available.")


def stop():
    """Keep the loaded model resident between conversations."""
    return None


def speak(text):
    """Generate a 24 kHz WAV file using the already-loaded voice pipeline."""
    text = str(text or "").strip()
    if not text:
        return None

    wait_until_ready()

    output_path = OUTPUT_DIR / f"turbo_voice_{uuid.uuid4().hex}.wav"

    with _synthesis_lock:
        audio_chunks = []

        for result in pipeline(
            text,
            voice=VOICE_BLEND_NAME,
            speed=1.0,
        ):
            if result.audio is None:
                continue

            audio_chunks.append(
                result.audio.detach().cpu().numpy().reshape(-1)
            )

        if not audio_chunks:
            raise RuntimeError("Kokoro did not produce any audio for the supplied text.")

        audio = np.concatenate(audio_chunks)
        sf.write(
            str(output_path),
            audio,
            SAMPLE_RATE,
            subtype="PCM_16",
        )

    return output_path
