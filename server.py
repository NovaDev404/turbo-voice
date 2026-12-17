import argparse
import time

import wakeword
import stt
import tts
import web_server
from max_api import MaxAPI, MaxAPIError, is_confirmation

parser = argparse.ArgumentParser(description="Turbo Voice")
parser.add_argument("--https", action="store_true", help="Enable HTTPS with SSL certificates from certs/")
args = parser.parse_args()

tts.start()
web_server.start_in_thread(host="0.0.0.0", port=5009, use_https=args.https)
print("[STARTUP] Waiting for Phonon TTS and warm-up...")
tts.wait_until_ready()
print("[STARTUP] Phonon TTS is ready.")

max_api = MaxAPI()
ww = wakeword.WakeWord()
CONVERSATION_TIMEOUT = 5.0


def speak(text):
    audio_path = tts.speak(text)
    if audio_path is not None:
        web_server.send_tts(audio_path)
        web_server.wait_for_tts_finished()


def confirm_with_voice(description):
    speak(f"Turbo Max is requesting approval: {description}. Say yes to approve, or no to deny.")
    stt.flush()
    return is_confirmation(stt.listen(no_speech_timeout=8.0))


try:
    print("[STARTUP] Connecting to Turbo Max...")
    max_api.connect()
    print("[STARTUP] Turbo Max connected.")

    while True:
        ww.wait()
        web_server.send_wake_word_detected()
        web_server.send_conversation_start()
        print("[VOICE] Wake word detected")

        pending_text = None
        try:
            while True:
                if pending_text is None:
                    stt.flush()
                    pending_text = stt.listen()
                if not pending_text:
                    break

                user_text = pending_text
                pending_text = None
                print("You:", user_text)

                try:
                    response = max_api.send_message(user_text, on_approval=confirm_with_voice)
                except MaxAPIError as error:
                    print(f"[MAX API] {error}")
                    response = "I'm having trouble connecting to Turbo Max. Please try again."

                print("Turbo:", response)
                speak(response)

                stt.flush()
                print("Listening for follow-up...")
                follow_up = stt.listen(no_speech_timeout=CONVERSATION_TIMEOUT)
                if not follow_up:
                    print("[VOICE] Conversation ended")
                    break
                pending_text = follow_up
        finally:
            web_server.send_conversation_end()

finally:
    tts.stop()
