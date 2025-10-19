# -*- coding: utf-8 -*-
import os
import json
import pyttsx3
from tqdm import tqdm
import time

# --- Setup paths ---
json_path = r"resumes\interview_questions.json"
output_dir = r"audio_questions_wav"
os.makedirs(output_dir, exist_ok=True)

# --- Load questions ---
with open(json_path, "r", encoding="utf-8") as f:
    data = json.load(f)
questions = data.get("interview_questions", [])
if not questions:
    raise ValueError("No questions found in JSON file.")

print(f"Generating {len(questions)} WAV audio files...\n")

# --- Process questions safely ---
for i, q in enumerate(tqdm(questions, desc="Processing", unit="file"), start=1):
    text = q.get("question", "").strip()
    if not text:
        continue

    # Save directly as WAV
    filename = os.path.join(output_dir, f"q{i}.wav")

    try:
        engine = pyttsx3.init()
        engine.setProperty("rate", 220)     # faster speech
        engine.setProperty("volume", 1.0)
        engine.save_to_file(text, filename)
        engine.runAndWait()
        engine.stop()
        del engine
        time.sleep(0.2)
    except Exception as e:
        print(f"Error on question {i}: {e}")
        continue

print("\nAll questions converted successfully and saved in:", output_dir)
