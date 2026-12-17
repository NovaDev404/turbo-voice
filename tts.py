from pathlib import Path
import os
import tempfile
import uuid
import threading

import ptts


OUTPUT_DIR = Path(tempfile.gettempdir()) / "turbo_voice_tts"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_ID = "hf://gradium/phonon-31m-en"
LANGUAGE = "en"
QUANT = "q8_0"
VOICE = "Teddy"
CPU_THREADS = max(1, min(4, os.cpu_count() or 4))

pipeline = None
loading_thread = None
loading_error = None

_state_lock = threading.Lock()
_synthesis_lock = threading.Lock()


def _load_model():
    """Load Phonon 31M and warm up its inference path."""
    global pipeline, loading_error

    try:
        print("Loading Phonon 31M TTS model...")
        # Phonon recommends setting the thread pool before constructing TTS.
        # Four threads is a good default for a single speech stream.
        ptts.set_num_threads(CPU_THREADS)

        loaded_pipeline = ptts.TTS(
            MODEL_ID,
            device="cpu",
            quant=QUANT,
            lang=LANGUAGE,
        )

        print(
            "Phonon runtime ready: "
            f"device={loaded_pipeline.device}, "
            f"quant={loaded_pipeline.quant}, "
            f"sample_rate={loaded_pipeline.sample_rate} Hz, "
            f"threads={CPU_THREADS}, voice={VOICE}"
        )

        print("Warming up Phonon inference...")
        with _synthesis_lock:
            warmup_audio = loaded_pipeline.synth("Turbo is ready.", voice=VOICE)
        del warmup_audio

        pipeline = loaded_pipeline
        print("Phonon 31M TTS is ready.")

    except Exception as error:
        loading_error = error
        print(f"Phonon TTS model loading failed: {error}")


def start():
    """Begin loading Phonon in the background; safe to call more than once."""
    global loading_thread, loading_error

    with _state_lock:
        if pipeline is not None:
            return

        if loading_thread is not None and loading_thread.is_alive():
            return

        loading_error = None
        loading_thread = threading.Thread(
            target=_load_model,
            name="phonon-tts-loader",
            daemon=True,
        )
        loading_thread.start()


def wait_until_ready():
    """Block until Phonon is loaded and its inference path has been warmed up."""
    start()

    with _state_lock:
        thread = loading_thread

    if thread is not None:
        thread.join()

    if loading_error is not None:
        raise RuntimeError(
            f"Phonon TTS model initialisation failed: {loading_error}"
        ) from loading_error

    if pipeline is None:
        raise RuntimeError("Phonon TTS model is not available.")


def stop():
    """Keep the loaded model resident between conversations."""
    return None


def speak(text):
    """Generate a mono 24 kHz WAV using the already-loaded Phonon model."""
    text = str(text or "").strip()
    if not text:
        return None

    wait_until_ready()

    output_path = OUTPUT_DIR / f"turbo_voice_{uuid.uuid4().hex}.wav"

    with _synthesis_lock:
        pipeline.save(output_path, text, voice=VOICE)

    if not output_path.is_file() or output_path.stat().st_size <= 44:
        raise RuntimeError("Phonon did not produce audio for the supplied text.")

    return output_path
