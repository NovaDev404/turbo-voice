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
    if audio_path is None:
        return
    if web_server.send_tts(audio_path):
        web_server.wait_for_tts_finished()


def announce_tool_status(status):
    """Show and speak the current Max tool activity over the thinking pulse."""
    status = str(status or "").strip()
    if not status:
        return

    web_server.send_status(status)
    try:
        speak(status)
    except Exception as error:
        print(f"[TTS] Could not speak tool status: {error}")
    web_server.send_status("Thinking…")


def confirm_with_voice(description):
    web_server.send_status("Requesting approval")
    speak(
        f"Turbo Max is requesting approval: {description}. "
        "Say yes to approve, or no to deny."
    )

    web_server.send_status("Listening for approval")
    web_server.send_microphone_state(True)
    try:
        stt.flush()
        answer = stt.listen(no_speech_timeout=8.0)
    finally:
        web_server.send_microphone_state(False)
        web_server.send_status("Thinking…")

    return is_confirmation(answer)


try:
    web_server.send_status("Waiting for wake word")
    web_server.send_microphone_state(True)

    while True:
        ww.wait()
        web_server.send_wake_word_detected()
        web_server.send_conversation_start()
        web_server.send_status("Listening for your request")
        web_server.send_microphone_state(True)
        print("[VOICE] Wake word detected")

        pending_text = None
        conversation_created = False

        try:
            while True:
                if pending_text is None:
                    web_server.send_status("Listening for your request")
                    web_server.send_microphone_state(True)
                    stt.flush()
                    pending_text = stt.listen()

                if not pending_text:
                    break

                user_text = pending_text
                pending_text = None
                print("You:", user_text)

                web_server.send_status("Thinking…")
                web_server.send_thinking_start()
                try:
                    try:
                        # Each wake-word session gets its own Max conversation.
                        if not conversation_created:
                            web_server.send_status("Creating a new chat")
                            max_api.new_conversation()
                            conversation_created = True

                        response = max_api.send_message(
                            user_text,
                            on_approval=confirm_with_voice,
                            on_status=announce_tool_status,
                        )
                    except MaxAPIError as error:
                        print(f"[MAX API] {error}")
                        response = "I'm having trouble connecting to Turbo Max. Please try again."
                finally:
                    # Stop the pulse before the final answer is spoken.
                    web_server.send_thinking_end()

                print("Turbo:", response)
                web_server.send_status("Speaking response")
                speak(response)

                web_server.send_status("Listening for follow-up")
                web_server.send_microphone_state(True)
                stt.flush()
                print("Listening for follow-up...")
                follow_up = stt.listen(no_speech_timeout=CONVERSATION_TIMEOUT)

                if not follow_up:
                    print("[VOICE] Conversation ended")
                    break

                pending_text = follow_up
        finally:
            web_server.send_conversation_end()
            web_server.send_status("Waiting for wake word")
            web_server.send_microphone_state(True)

finally:
    web_server.send_thinking_end()
    tts.stop()
