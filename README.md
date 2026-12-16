# J.A.R.V.I.S.

The server for a voice-controlled AI assistant that listens, processes, and responds like Tony Stark's AI assistant, J.A.R.V.I.S., from the MCU.

## Speed

On average, J.A.R.V.I.S. responds in about 2-4 seconds on CPU after the user finishes talking.

## How It Works

1. **Wake Word Detection** - Streams microphone audio over websocket to the server and continuously listens for either "Turbo" or "Hey Turbo" using two custom OpenWakeWord ONNX models
2. **Speech-to-Text** - Transcribes your voice input using Faster Whisper with Whisper Distil, and Silero VAD
3. **AI Processing** - Generates near-instant responses using Cerebras and a J.A.R.V.I.S. optimised system prompt
4. **Text-to-Speech** - Generates speech with Kokoro-82M using a weighted 70% am_onyx / 20% af_heart / 10% af_bella voice blend

## Technologies

- **OpenWakeWord** - Runs both custom wake word models in parallel: `models/turbo.onnx` and `models/hey_turbo.onnx`
- **ONNX Runtime** - Runs the custom ONNX wake word models
- **Faster Whisper** - Speech recognition using `distil-small.en`
- **Silero VAD** - Voice activity detection
- **Cerebras** - AI inference using `qwen3.8-27b`
- **Kokoro-82M** - Neural text-to-speech with a weighted `am_onyx` / `af_heart` / `af_bella` voice blend
