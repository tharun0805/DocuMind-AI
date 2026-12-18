import io
import os
from loguru import logger


def transcribe_audio_file(audio_bytes: bytes) -> dict:
    key = os.getenv("GROQ_API_KEY", "")
    if key and key != "your_groq_key_here":
        try:
            from groq import Groq
            result = Groq(api_key=key, timeout=20.0).audio.transcriptions.create(
                file=("question.wav", audio_bytes),
                model="whisper-large-v3-turbo",
                response_format="json",
            )
            text = result.text.strip()
            if text:
                return {"success": True, "text": text}
        except Exception as exc:
            logger.warning(f"Groq transcription unavailable: {type(exc).__name__}")
    try:
        import speech_recognition as sr
    except ImportError:
        return {"success": False, "text": "", "error": "Speech recognition is not installed. Please type your question."}
    try:
        recognizer = sr.Recognizer()

        audio_io = io.BytesIO(audio_bytes)

        with sr.AudioFile(audio_io) as source:
            audio = recognizer.record(source)

        text = recognizer.recognize_google(audio)
        logger.info(f"Voice transcribed successfully: {text}")

        return {
            "success": True,
            "text": text
        }

    except sr.UnknownValueError:
        logger.warning("Could not understand audio")
        return {
            "success": False,
            "text": "",
            "error": "Could not understand the audio. Please speak clearly and try again."
        }

    except sr.RequestError as e:
        logger.error(f"Speech recognition service error: {type(e).__name__}")
        return {
            "success": False,
            "text": "",
            "error": "Speech recognition service unavailable. Please type your question."
        }

    except Exception as e:
        logger.error(f"Voice transcription error: {str(e)}")
        return {
            "success": False,
            "text": "",
            "error": "Voice input failed. Please type your question."
        }
