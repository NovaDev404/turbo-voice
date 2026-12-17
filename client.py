#!/usr/bin/env python3
"""Command-line Python client for the Turbo Voice web audio interface.

This is a client-only port of the browser code in templates/index.html.
The existing Turbo Voice server still performs wake-word detection, STT,
Turbo Max requests, approvals and Phonon TTS generation. This program only
captures/sends microphone PCM and receives/plays the server's WAV responses.
"""

from __future__ import annotations

import argparse
import io
import math
import queue
import sys
import threading
import time
from collections import deque
from typing import Any

import numpy as np
import sounddevice as sd
import soundfile as sf
import socketio
from scipy.signal import lfilter, resample_poly


SAMPLE_RATE = 16000
THINKING_NOTES = (
    (174.61, 0.00, 0.045),  # F3
    (261.63, 0.14, 0.035),  # C4
    (329.63, 0.28, 0.025),  # E4
    (392.00, 0.42, 0.020),  # G4
)
THINKING_PULSE_SECONDS = 3.2
THINKING_REPEAT_SECONDS = 2.9
THINKING_FADE_SECONDS = 0.18


class Terminal:
    """Small thread-safe status display for the command line."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._last_status = ""

    def status(self, message: str) -> None:
        message = str(message or "").strip()
        if not message:
            return
        with self._lock:
            if message == self._last_status:
                return
            self._last_status = message
            print(f"\r\033[2K[Turbo Voice] {message}", flush=True)

    def info(self, message: str) -> None:
        with self._lock:
            print(f"\n{message}", flush=True)

    def error(self, message: str) -> None:
        with self._lock:
            print(f"\n[ERROR] {message}", file=sys.stderr, flush=True)


class AudioOutput:
    """Mixes server-generated TTS and the browser's F Major 9 thinking pulse."""

    def __init__(self, device: int | str | None = None, thinking_sound: bool = True):
        info = sd.query_devices(device, "output")
        self.sample_rate = int(round(float(info["default_samplerate"])))
        self.device = device
        self.thinking_sound = thinking_sound

        self._lock = threading.Lock()
        self._pending: deque[np.ndarray] = deque()
        self._current: np.ndarray | None = None
        self._position = 0
        self._tts_active = False
        self.tts_finished = threading.Event()
        self.tts_finished.set()

        self._thinking_started: float | None = None
        self._thinking_stopped: float | None = None
        self._filter_zi = np.zeros(1, dtype=np.float64)
        self._filter_alpha = 1.0 - math.exp(
            -2.0 * math.pi * 650.0 / self.sample_rate
        )

        self.stream = sd.OutputStream(
            device=device,
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32",
            blocksize=1024,
            callback=self._audio_callback,
        )
        self.stream.start()

    def start_thinking(self) -> None:
        if not self.thinking_sound:
            return
        with self._lock:
            self._thinking_started = time.monotonic()
            self._thinking_stopped = None
            self._filter_zi[:] = 0

    def stop_thinking(self) -> None:
        if not self.thinking_sound:
            return
        with self._lock:
            if self._thinking_started is not None and self._thinking_stopped is None:
                self._thinking_stopped = time.monotonic()

    def queue_tts(self, audio: np.ndarray) -> None:
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        if audio.size == 0:
            raise ValueError("The received TTS audio is empty.")
        with self._lock:
            self._pending.append(audio)
            self._tts_active = True
            self.tts_finished.clear()

    def _mix_tts(self, output: np.ndarray) -> None:
        with self._lock:
            offset = 0
            while offset < output.size:
                if self._current is None:
                    if not self._pending:
                        break
                    self._current = self._pending.popleft()
                    self._position = 0

                remaining = self._current.size - self._position
                count = min(output.size - offset, remaining)
                output[offset:offset + count] += self._current[
                    self._position:self._position + count
                ]
                offset += count
                self._position += count

                if self._position >= self._current.size:
                    self._current = None
                    self._position = 0

            if self._current is None and not self._pending and self._tts_active:
                self._tts_active = False
                self.tts_finished.set()

    def _render_thinking(self, frames: int) -> np.ndarray:
        pulse = np.zeros(frames, dtype=np.float64)

        with self._lock:
            started = self._thinking_started
            stopped = self._thinking_stopped
        if started is None:
            return pulse.astype(np.float32)

        block_start = time.monotonic()
        times = block_start + np.arange(frames, dtype=np.float64) / self.sample_rate
        block_end = times[-1] if frames else block_start

        first_cycle = max(
            0, int(math.floor((block_start - started - THINKING_PULSE_SECONDS)
                              / THINKING_REPEAT_SECONDS))
        )
        last_cycle = max(
            0, int(math.floor((block_end - started) / THINKING_REPEAT_SECONDS))
        )

        for cycle in range(first_cycle, last_cycle + 1):
            pulse_start = started + cycle * THINKING_REPEAT_SECONDS
            age = times - pulse_start

            for frequency, delay, volume in THINKING_NOTES:
                local = age - delay
                active = (local >= 0.0) & (local <= THINKING_PULSE_SECONDS)
                if not np.any(active):
                    continue

                t = local[active]
                attack = THINKING_PULSE_SECONDS * 0.45
                attack_progress = np.clip(t / attack, 0.0, 1.0)
                release_progress = np.clip(
                    (t - attack) / (THINKING_PULSE_SECONDS - attack), 0.0, 1.0
                )
                floor = 0.0001
                envelope = np.where(
                    t < attack,
                    floor * np.power(volume / floor, attack_progress),
                    volume * np.power(floor / volume, release_progress),
                )
                phase = 2.0 * np.pi * (
                    frequency * t + 0.5 * (1.5 / THINKING_PULSE_SECONDS) * t * t
                )
                pulse[active] += np.sin(phase) * envelope

        pulse *= 0.9

        if stopped is not None:
            fade = np.clip(1.0 - (times - stopped) / THINKING_FADE_SECONDS, 0.0, 1.0)
            pulse *= fade
            if block_end >= stopped + THINKING_FADE_SECONDS:
                with self._lock:
                    if self._thinking_stopped == stopped:
                        self._thinking_started = None
                        self._thinking_stopped = None
                        self._filter_zi[:] = 0

        filtered, self._filter_zi = lfilter(
            [self._filter_alpha],
            [1.0, -(1.0 - self._filter_alpha)],
            pulse,
            zi=self._filter_zi,
        )
        return filtered.astype(np.float32)

    def _audio_callback(self, outdata: np.ndarray, frames: int, _time: Any, status: Any) -> None:
        if status:
            # PortAudio status flags are transient; avoid flooding the terminal.
            pass
        mixed = np.zeros(frames, dtype=np.float32)
        self._mix_tts(mixed)
        if self.thinking_sound:
            mixed += self._render_thinking(frames)
        outdata[:, 0] = np.clip(mixed, -1.0, 1.0)

    def close(self) -> None:
        try:
            self.stream.stop()
        finally:
            self.stream.close()


class TurboVoiceCLI:
    def __init__(
        self,
        server_url: str,
        input_device: int | str | None = None,
        output_device: int | str | None = None,
        thinking_sound: bool = True,
    ) -> None:
        self.server_url = server_url.rstrip("/")
        self.terminal = Terminal()
        self.sio = socketio.Client(
            reconnection=True,
            reconnection_attempts=0,
            reconnection_delay=1,
            reconnection_delay_max=5,
            logger=False,
            engineio_logger=False,
        )

        self._state_lock = threading.Lock()
        self._emit_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._closed = False
        self._connected = False
        self._assistant_busy = False
        self._tts_playing = False
        self._audio_queue: queue.Queue[bytes] = queue.Queue(maxsize=48)

        self.output = AudioOutput(output_device, thinking_sound)
        self.input_device = input_device
        self.input_stream: sd.InputStream | None = None
        self.input_sample_rate = SAMPLE_RATE

        self._register_events()

    def _register_events(self) -> None:
        @self.sio.event
        def connect() -> None:
            with self._state_lock:
                self._connected = True
            self._emit("sample_rate", self.input_sample_rate)
            self.terminal.status("Connected — waiting for wake word")

        @self.sio.event
        def disconnect() -> None:
            with self._state_lock:
                self._connected = False
            self.terminal.status("Disconnected — waiting for reconnection")

        @self.sio.event
        def connect_error(data: Any) -> None:
            self.terminal.error(f"Socket.IO connection failed: {data}")

        @self.sio.on("status_update")
        def status_update(data: Any) -> None:
            message = data if isinstance(data, str) else (data or {}).get("message", "")
            if message:
                self.terminal.status(message)

        @self.sio.on("thinking_start")
        def thinking_start() -> None:
            self._discard_pending_audio()
            with self._state_lock:
                self._assistant_busy = True
            self.output.start_thinking()

        @self.sio.on("thinking_end")
        def thinking_end() -> None:
            self.output.stop_thinking()

        @self.sio.on("microphone_state")
        def microphone_state(data: Any) -> None:
            active = bool((data or {}).get("active", False))
            if not active:
                self._discard_pending_audio()
            with self._state_lock:
                self._assistant_busy = not active

        @self.sio.on("wake_word_detected")
        def wake_word_detected() -> None:
            self.terminal.info("Wake word detected")

        @self.sio.on("conversation_start")
        def conversation_start() -> None:
            self.terminal.status("Listening for your request")

        @self.sio.on("conversation_end")
        def conversation_end() -> None:
            self.terminal.status("Waiting for wake word")

        @self.sio.on("tts_audio")
        def tts_audio(data: Any) -> None:
            self._handle_tts_audio(data)

    def _emit(self, event: str, data: Any = None) -> None:
        if not self.sio.connected:
            return
        try:
            with self._emit_lock:
                if data is None:
                    self.sio.emit(event)
                else:
                    self.sio.emit(event, data)
        except Exception as error:
            self.terminal.error(f"Could not send {event}: {error}")

    def _discard_pending_audio(self) -> None:
        while True:
            try:
                self._audio_queue.get_nowait()
            except queue.Empty:
                break

    def _audio_allowed(self) -> bool:
        with self._state_lock:
            return (
                self._connected
                and not self._assistant_busy
                and not self._tts_playing
                and not self._stop_event.is_set()
            )

    def _microphone_callback(
        self, indata: np.ndarray, _frames: int, _time: Any, status: Any
    ) -> None:
        if status or not self._audio_allowed():
            return

        chunk = indata.copy().tobytes()
        try:
            self._audio_queue.put_nowait(chunk)
        except queue.Full:
            try:
                self._audio_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._audio_queue.put_nowait(chunk)
            except queue.Full:
                pass

    def _open_microphone(self) -> None:
        # Match the browser's 16 kHz AudioContext when the device supports it.
        try:
            stream = sd.InputStream(
                device=self.input_device,
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="int16",
                blocksize=1024,
                callback=self._microphone_callback,
            )
            stream.start()
            self.input_stream = stream
            self.input_sample_rate = int(round(stream.samplerate))
        except Exception as first_error:
            try:
                if "stream" in locals():
                    stream.close()
            except Exception:
                pass

            info = sd.query_devices(self.input_device, "input")
            fallback_rate = int(round(float(info["default_samplerate"])))
            self.terminal.info(
                f"16 kHz capture is unavailable; using the microphone's "
                f"default rate ({fallback_rate} Hz). The server will resample it."
            )
            try:
                stream = sd.InputStream(
                    device=self.input_device,
                    samplerate=fallback_rate,
                    channels=1,
                    dtype="int16",
                    blocksize=1024,
                    callback=self._microphone_callback,
                )
                stream.start()
                self.input_stream = stream
                self.input_sample_rate = int(round(stream.samplerate))
            except Exception as second_error:
                raise RuntimeError(
                    f"Could not open the microphone. 16 kHz error: {first_error}; "
                    f"default-rate error: {second_error}"
                ) from second_error

    def _audio_sender(self) -> None:
        while not self._stop_event.is_set():
            try:
                chunk = self._audio_queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if self._audio_allowed():
                self._emit("audio_data", chunk)

    def _handle_tts_audio(self, data: Any) -> None:
        # The WAV is generated by Phonon on the Turbo Voice server, not locally.
        self._discard_pending_audio()
        with self._state_lock:
            self._tts_playing = True

        try:
            if not isinstance(data, (bytes, bytearray, memoryview)):
                data = bytes(data)
            audio, source_rate = sf.read(
                io.BytesIO(bytes(data)),
                dtype="float32",
                always_2d=True,
            )
            if audio.size == 0:
                raise ValueError("The server sent an empty WAV file.")

            mono = audio.mean(axis=1)
            source_rate = int(source_rate)
            if source_rate != self.output.sample_rate:
                divisor = math.gcd(source_rate, self.output.sample_rate)
                mono = resample_poly(
                    mono,
                    self.output.sample_rate // divisor,
                    source_rate // divisor,
                )

            self.output.queue_tts(mono)
            threading.Thread(
                target=self._finish_tts_playback,
                name="turbo-tts-playback",
                daemon=True,
            ).start()
        except Exception as error:
            with self._state_lock:
                self._tts_playing = False
            self.terminal.error(f"Could not play Turbo's response: {error}")
            threading.Thread(
                target=self._notify_tts_finished,
                name="turbo-tts-error-recovery",
                daemon=True,
            ).start()

    def _finish_tts_playback(self) -> None:
        self.output.tts_finished.wait()
        with self._state_lock:
            self._tts_playing = False
        self._notify_tts_finished()

    def _notify_tts_finished(self) -> None:
        # Match the browser's 500 ms output-buffer drain delay.
        time.sleep(0.5)
        self._emit("tts_finished")

    def run(self) -> None:
        self.terminal.info("Turbo Voice — Python CLI")
        self.terminal.info(f"Connecting to {self.server_url}")
        self._open_microphone()

        try:
            self.sio.connect(self.server_url, wait_timeout=15)
            sender = threading.Thread(
                target=self._audio_sender,
                name="turbo-microphone-sender",
                daemon=True,
            )
            sender.start()

            self.terminal.info("Microphone active. Say “Turbo” or “Hey Turbo”.")
            self.terminal.info("Press Ctrl+C or type q and press Enter to quit.")

            while not self._stop_event.is_set():
                try:
                    command = input()
                except EOFError:
                    break
                if command.strip().lower() in {"q", "quit", "exit"}:
                    break
        finally:
            self.close()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._stop_event.set()
        with self._state_lock:
            self._connected = False
        try:
            if self.input_stream is not None:
                self.input_stream.stop()
                self.input_stream.close()
                self.input_stream = None
        except Exception:
            pass
        try:
            if self.sio.connected:
                self.sio.disconnect()
        except Exception:
            pass
        try:
            self.output.close()
        except Exception:
            pass
        self.terminal.info("Turbo Voice stopped.")


def list_devices() -> None:
    print(sd.query_devices())


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Command-line microphone/audio client for Turbo Voice."
    )
    parser.add_argument(
        "--server",
        default="http://192.168.1.71:5009",
        help="Turbo Voice server URL (default: http://192.168.1.71:5009)",
    )
    parser.add_argument("--input-device", type=int, help="PortAudio microphone device ID.")
    parser.add_argument("--output-device", type=int, help="PortAudio speaker device ID.")
    parser.add_argument(
        "--no-thinking-sound",
        action="store_true",
        help="Disable the F Major 9 thinking pulse.",
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="List available audio devices and exit.",
    )
    args = parser.parse_args()

    if args.list_devices:
        list_devices()
        return 0

    client: TurboVoiceCLI | None = None
    try:
        client = TurboVoiceCLI(
            server_url=args.server,
            input_device=args.input_device,
            output_device=args.output_device,
            thinking_sound=not args.no_thinking_sound,
        )
        client.run()
        return 0
    except KeyboardInterrupt:
        if client is not None:
            client.close()
        print("\nTurbo Voice stopped.")
        return 0
    except Exception as error:
        if client is not None:
            try:
                client.close()
            except Exception:
                pass
        print(f"\n[ERROR] {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
