import os
import pyttsx3
import whisper
import time
from typing import Optional
from ..config import config

class AudioService:
    def __init__(self):
        self.model = None
        # Eager load whisper to avoid runtime delay
        print("[INFO] Initializing AudioService...")
        self.load_whisper() 

    def load_whisper(self):
        if not self.model:
            print("[INFO] Loading Whisper model (medium.en)...")
            self.model = whisper.load_model("medium.en")
            print("[INFO] Whisper model loaded successfully.")
        else:
            # print("[DEBUG] Whisper model already loaded.")
            pass

    def generate_question_audio(self, text: str, question_id: int, session_id: str) -> str:
        """
        Generates TTS audio for a question and saves it to a file.
        Returns the absolute path to the generated file.
        """
        # Encapsulate by session_id to avoid collision between sessions
        filename = f"s_{session_id}_q{question_id}.wav"
        file_path = os.path.join(config.AUDIO_DIR, filename)
        
        # If file already exists, return it (caching within session is fine)
        if os.path.exists(file_path):
            return file_path

        try:
            # Re-initialize engine per call to avoid loop issues
            engine = pyttsx3.init()
            engine.setProperty("rate", 200)
            engine.setProperty("volume", 1.0)
            engine.save_to_file(text, file_path)
            engine.runAndWait()
            del engine
            
            time.sleep(0.1) 
            return file_path
        except Exception as e:
            print(f"Error generating TTS for question {question_id}: {e}")
            return ""

    def convert_webm_to_wav(self, webm_path: str) -> str:
        """
        Converts WebM audio to WAV using ffmpeg.
        Returns path to the new WAV file.
        """
        wav_path = webm_path.rsplit('.', 1)[0] + ".wav"
        
        # -y to overwrite, -ar 16000 for 16kHz (optimal for Whisper), -ac 1 for mono
        command = f"ffmpeg -i \"{webm_path}\" -ar 16000 -ac 1 -c:a pcm_s16le \"{wav_path}\" -y"
        
        try:
            # Run ffmpeg command
            exit_code = os.system(command)
            if exit_code != 0:
                print(f"FFMPEG conversion failed for {webm_path}")
                return ""
            return wav_path
        except Exception as e:
            print(f"Error converting audio: {e}")
            return ""

    def check_silence(self, wav_path: str, threshold: int = 300) -> bool:
        """
        Checks if the WAV file is silent by analyzing RMS amplitude.
        Threshold is heuristic; typical silence is < 300-500 depending on mic gain.
        """
        import wave
        import audioop
        
        try:
            with wave.open(wav_path, 'rb') as wf:
                # Read specific amount of frames or all
                # Check chunks
                is_silent = True
                while True:
                    data = wf.readframes(1024)
                    if not data:
                        break
                    rms = audioop.rms(data, wf.getsampwidth())
                    # Debug logging for silence check
                    # print(f"DEBUG: RMS level {rms}") 
                    if rms > threshold:
                        is_silent = False
                        break
                if is_silent:
                    print(f"WARNING: Audio file {wav_path} is considered silent (Max RMS < {threshold})")
                return is_silent
        except Exception as e:
            print(f"Error checking silence: {e}")
            return False # Assume not silent if error

    def transcribe_audio(self, audio_path: str) -> str:
        """
        Transcribes an audio file using Whisper.
        Handles conversion if file is webm.
        """
        self.load_whisper() # Ensure loaded
        
        # Check if conversion needed
        if audio_path.endswith('.webm'):
            converted_path = self.convert_webm_to_wav(audio_path)
            if converted_path:
                audio_path = converted_path
            else:
                return "" # Conversion failed
        
        # Check for silence before transcribing
        # For debugging: Process even if silent, but log it.
        is_silent = self.check_silence(audio_path)
        if is_silent:
            print(f"[WARNING] Silence detected in {audio_path}, but proceeding for debug.")
            # return "" <--- DISABLED FOR DEBUGGING

        try:
            print(f"[DEBUG] Starting transcription for {audio_path}")
            
            # Options to reduce hallucinations and improve accuracy
            # initial_prompt provides context so it knows what to expect
            # temperature=0 makes it deterministic (less creative/random)
            # condition_on_previous_text=False prevents it from getting stuck in loops
            result = self.model.transcribe(
                audio_path, 
                language="en",
                temperature=0.0,
                condition_on_previous_text=False,
                initial_prompt="The following is a technical interview answer about software engineering, coding, system design, python, javascript, and machine learning."
            )
            text = result.get("text", "").strip()
            
            print(f"[DEBUG] Raw Whisper Output: '{text}'")
            
            # Filter common hallucinations
            if text.lower() in ["you.", "you", "thanks.", "thank you.", "subtitles by ..."]:
                print(f"[DEBUG] Filtered out hallucination: '{text}'")
                return ""
            
            return text
        except Exception as e:
            print(f"Error transcribing audio {audio_path}: {e}")
            return ""

audio_service = AudioService()
