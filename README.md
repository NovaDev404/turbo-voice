# Turbo Voice

Turbo Voice is the local voice client for Turbo Max. It handles microphone capture, wake-word detection, speech recognition and speech playback. Assistant intelligence and actions are handled by the private Turbo Max API.

## Architecture

1. **Wake word detection** — OpenWakeWord listens for "Turbo" or "Hey Turbo".
2. **Speech-to-text** — Faster Whisper with Silero VAD transcribes speech locally.
3. **Assistant processing** — transcripts are sent to Turbo Max. Max owns conversation history, models, memory, tools, Howard security checks and approvals.
4. **Approval handling** — Max approval requests are presented through the voice interface and decisions are sent back to Max.
5. **Text-to-speech** — Phonon 31M generates speech locally using Teddy.

Turbo Voice has no independent AI provider, system prompt, memory store, tool registry or tool execution layer.

## Turbo Max connection

Configure these variables in the local Turbo Voice `.env` file:

```env
TURBO_MAX_API_URL=http://127.0.0.1:3102
TURBO_MAX_API_TOKEN=your_TURBO_MAX_API_TOKEN
```

The default URL is the private Max API listener on port **3102**. The token must match `TURBO_MAX_API_TOKEN` in Turbo Ecosystem. Keep it in the local `.env` file and never commit it or expose it to the browser.

Turbo Voice does not use the Assist HTTP API on port 3101.

## Voice

Turbo Voice uses **Teddy**, a male UK English voice from Gradium's Phonon voice catalogue. Speech is generated locally with Phonon 31M through the Rust-based `ptts` runtime.

The selected voice is configured in `tts.py`:

```python
VOICE = "Teddy"
```

## Wake-word sessions and activity

Each wake-word activation starts a **new Turbo Max chat**. Follow-up requests made during that same voice session stay in its chat; once the session times out, the next wake word starts another chat.

The web interface reports the current state, including wake-word waiting, speech capture, chat creation, thinking, tool activity, approvals and response playback. While Max is working, the red orb is accompanied by a looping F Major 9 pulse. Max tool progress is spoken over that pulse, which stops before the final answer is played.

## Technologies

- **OpenWakeWord** — custom ONNX wake-word models.
- **ONNX Runtime** — wake-word inference.
- **Faster Whisper** — local speech recognition using `distil-small.en`.
- **Silero VAD** — voice activity detection.
- **Turbo Max API** — assistant responses, persistent conversations, memory, tools and approvals.
- **Phonon 31M** — local British English text-to-speech using Teddy.

## Installation

Install dependencies:

```bash
uv pip install --python .venv/bin/python -r requirements.txt
uv pip install --python .venv/bin/python --no-deps --upgrade "openwakeword==0.6.0"
```

Create a local `.env` containing the Turbo Max API URL and token, then start:

```bash
.venv/bin/python server.py
```

OpenWakeWord's ONNX feature-extraction and Silero VAD models are downloaded automatically on first startup into `models/openwakeword/`.
