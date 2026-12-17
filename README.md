# J.A.R.V.I.S.

The server for a voice-controlled AI assistant that listens, processes, and responds like Tony Stark's AI assistant, J.A.R.V.I.S., from the MCU.

## Speed

On average, J.A.R.V.I.S. responds in about 2-4 seconds on CPU after the user finishes talking.

## How It Works

1. **Wake Word Detection** - Streams microphone audio over websocket to the server and continuously listens for either "Turbo" or "Hey Turbo" using two custom OpenWakeWord ONNX models
2. **Speech-to-Text** - Transcribes your voice input using Faster Whisper with Whisper Distil, and Silero VAD
3. **AI Processing** - Generates near-instant responses using Cerebras and a J.A.R.V.I.S. optimised system prompt
4. **Text-to-Speech** - Generates natural British English speech locally with Phonon 31M, using the Teddy voice

## Voice

Turbo Voice uses **Teddy**, a male UK English voice from Gradium's Phonon voice catalogue. Speech is generated locally with Phonon 31M through the Rust-based `ptts` runtime.

The selected voice is configured in `tts.py`:

```python
VOICE = "Teddy"
```

## Technologies

- **OpenWakeWord** - Runs both custom wake word models in parallel: `models/turbo.onnx` and `models/hey_turbo.onnx`
- **ONNX Runtime** - Runs the custom ONNX wake word models
- **Faster Whisper** - Speech recognition using `distil-small.en`
- **Silero VAD** - Voice activity detection
- **Cerebras** - AI inference using `qwen3.8-27b`
- **Phonon 31M** - Local British English text-to-speech using the Teddy voice and Rust-based `ptts` runtime

## Installation

Install the project's regular dependencies:

```bash
uv pip install --python .venv/bin/python -r requirements.txt
```

Install OpenWakeWord 0.6.0 separately without its TFLite dependency:

```bash
uv pip install --python .venv/bin/python --no-deps --upgrade "openwakeword==0.6.0"
```

Turbo Voice uses OpenWakeWord's ONNX inference backend. This avoids `tflite-runtime`, which does not publish a CPython 3.12 Linux wheel. The ONNX feature-extraction and Silero VAD models are downloaded automatically on first startup into `models/openwakeword/`.
