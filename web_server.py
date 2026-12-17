from flask import Flask, render_template, request
from flask_socketio import SocketIO
import threading
from pathlib import Path
import ssl

import audio_queue

app = Flask(__name__, static_folder="static")
app.config["SECRET_KEY"] = "turbo-voice-local"
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading")

_last_audio_client_sid = None
_audio_client_lock = threading.Lock()
_tts_finished_event = threading.Event()


@app.route("/")
def index():
    return render_template("index.html")


@socketio.on("audio_data")
def handle_audio(data):
    global _last_audio_client_sid
    with _audio_client_lock:
        _last_audio_client_sid = request.sid
    audio_queue.add_pcm_chunk(data)


@socketio.on("sample_rate")
def handle_sample_rate(rate):
    global _last_audio_client_sid
    with _audio_client_lock:
        _last_audio_client_sid = request.sid
    audio_queue.set_sample_rate(rate)


@socketio.on("tts_finished")
def handle_tts_finished():
    _tts_finished_event.set()


@socketio.on("disconnect")
def handle_disconnect():
    global _last_audio_client_sid
    with _audio_client_lock:
        if _last_audio_client_sid == request.sid:
            _last_audio_client_sid = None


def _client_sid():
    with _audio_client_lock:
        return _last_audio_client_sid


def send_status(message, sid=None):
    sid = sid or _client_sid()
    if not sid:
        return False
    socketio.emit("status_update", {"message": str(message or "")}, to=sid)
    return True


def send_thinking_start(sid=None):
    sid = sid or _client_sid()
    if not sid:
        return False
    socketio.emit("thinking_start", to=sid)
    return True


def send_thinking_end(sid=None):
    sid = sid or _client_sid()
    if not sid:
        return False
    socketio.emit("thinking_end", to=sid)
    return True


def send_microphone_state(active, sid=None):
    sid = sid or _client_sid()
    if not sid:
        return False
    socketio.emit("microphone_state", {"active": bool(active)}, to=sid)
    return True


def send_wake_word_detected(sid=None):
    sid = sid or _client_sid()
    if not sid:
        return False
    socketio.emit("wake_word_detected", to=sid)
    return True


def send_conversation_start(sid=None):
    sid = sid or _client_sid()
    if not sid:
        return False
    socketio.emit("conversation_start", to=sid)
    return True


def send_conversation_end(sid=None):
    sid = sid or _client_sid()
    if not sid:
        return False
    socketio.emit("conversation_end", to=sid)
    return True


def wait_for_tts_finished(timeout=30):
    _tts_finished_event.clear()
    return _tts_finished_event.wait(timeout=timeout)


def send_tts(audio_path, sid=None):
    path = Path(audio_path)
    if not path.is_file():
        raise FileNotFoundError(f"TTS audio file not found: {path}")
    sid = sid or _client_sid()
    if not sid:
        path.unlink(missing_ok=True)
        return False
    try:
        socketio.emit("tts_audio", path.read_bytes(), to=sid)
        return True
    finally:
        path.unlink(missing_ok=True)


def run_server(host="0.0.0.0", port=5009, use_https=False):
    ssl_context = None
    if use_https:
        cert_path = Path("certs/server.crt")
        key_path = Path("certs/server.key")
        if cert_path.exists() and key_path.exists():
            ssl_context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ssl_context.load_cert_chain(str(cert_path), str(key_path))
        else:
            print("SSL certificates not found in certs/, falling back to HTTP")
    protocol = "https" if ssl_context else "http"
    print(f"Turbo Voice server started on {protocol}://{host}:{port}")
    socketio.run(app, host=host, port=port, ssl_context=ssl_context, allow_unsafe_werkzeug=True)


def start_in_thread(host="0.0.0.0", port=5009, use_https=False):
    thread = threading.Thread(
        target=run_server,
        args=(host, port, use_https),
        daemon=True,
    )
    thread.start()
    return thread
