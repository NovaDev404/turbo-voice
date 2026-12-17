import time
import wakeword
import stt
import ai
import tts
import web_server
import argparse

parser = argparse.ArgumentParser(description="J.A.R.V.I.S. Voice Assistant")
parser.add_argument("--https", action="store_true", help="Enable HTTPS with SSL certificates from certs/")
args = parser.parse_args()

# Start loading Phonon immediately. This runs in the background while the
# web server starts, then we wait for the model and inference warm-up to finish
# before enabling wake-word listening.
tts.start()
web_server.start_in_thread(host="0.0.0.0", port=5009, use_https=args.https)
print("[STARTUP] Waiting for Phonon TTS and warm-up...")
tts.wait_until_ready()
print("[STARTUP] Phonon TTS is ready.")

ww = wakeword.WakeWord()

# Conversation listening timeout (seconds)
CONVERSATION_TIMEOUT = 5.0

try:
    while True:
        # Wait for wake word
        ww.wait()
        web_server.send_wake_word_detected()
        overall_start = time.time()
        print("[TIMING] Wake word detected")

        # Start conversation mode
        conversation_history = []
        web_server.send_conversation_start()

        text = None
        while True:
            if text is None:
                stt.flush()
                turn_start = time.time()
                text = stt.listen()

            if text:
                print("You:", text)

                response = ai.prompt(text, conversation_history)
                print("J.A.R.V.I.S:", response)

                conversation_history.append({"role": "user", "content": text})
                conversation_history.append({"role": "assistant", "content": response})

                audio_path = tts.speak(response)
                if audio_path is not None:
                    web_server.send_tts(audio_path)
                    tts_speak_elapsed = time.time() - turn_start
                    print(f"[TIMING] TTS audio sent to client in {tts_speak_elapsed:.2f}s")
                    web_server.wait_for_tts_finished()

                time.sleep(0.05)
                stt.flush()

                print("Listening for follow-up...")
                stt.flush()
                turn_start = time.time()
                follow_up = stt.listen(no_speech_timeout=CONVERSATION_TIMEOUT)
                print(f"Follow-up received: '{follow_up}'")

                if follow_up and follow_up.strip():
                    text = follow_up
                else:
                    print("Conversation ended - returning to wake word")
                    break
            else:
                print("No speech detected - returning to wake word")
                break

        conversation_history = []
        web_server.send_conversation_end()
        tts.stop()

finally:
    tts.stop()
