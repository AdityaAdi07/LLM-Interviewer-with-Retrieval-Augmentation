from pydub import AudioSegment
import os

# Folders
MP3_DIR = "audio_questions"       # Original MP3s
WAV_DIR = "audio_questions_wav"   # Converted WAVs
os.makedirs(WAV_DIR, exist_ok=True)

# Convert all MP3 files to WAV
for filename in os.listdir(MP3_DIR):
    if filename.endswith(".mp3"):
        mp3_path = os.path.join(MP3_DIR, filename)
        wav_path = os.path.join(WAV_DIR, filename.replace(".mp3", ".wav"))

        try:
            audio = AudioSegment.from_mp3(mp3_path)
            audio.export(wav_path, format="wav")
            print(f"Converted {filename} -> {wav_path}")
        except Exception as e:
            print(f"Failed to convert {filename}: {e}")
