# -*- coding: utf-8 -*-
import os
import json
import whisper
import pyttsx3

# --- CONFIG ---
JSON_PATH = "resumes/interview_questions.json"
OUTPUT_JSON = "transcript/interview_answers.json"
USER_WAV_DIR = "user_answers_wav"
os.makedirs(USER_WAV_DIR, exist_ok=True)

# --- Load questions ---
with open(JSON_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

questions = data.get("interview_questions", [])
if not questions:
    raise ValueError("No questions found in JSON")

# Handle both string and dict formats
for i, q in enumerate(questions):
    if isinstance(q, dict) and "question" in q:
        questions[i] = q["question"].strip()
    elif isinstance(q, str):
        questions[i] = q.strip()
    else:
        raise ValueError(f"Invalid question format at index {i}")

# --- Initialize Whisper ---
print("Loading Whisper model (small) for better transcription...")
model = whisper.load_model("small")

# --- Initialize pyttsx3 ---
engine = pyttsx3.init()
engine.setProperty("rate", 200)
engine.setProperty("volume", 1.0)

# --- Speak function ---
def speak(text):
    engine.say(text)
    engine.runAndWait()

# --- Record answer function ---
def record_answer(qnum, question_text):
    import speech_recognition as sr
    recognizer = sr.Recognizer()
    mic = sr.Microphone()
    print("Press Enter to start recording your answer...")
    input()
    print("Recording answer (max 15 seconds)...")
    with mic as source:
        recognizer.adjust_for_ambient_noise(source)
        audio = recognizer.listen(source, phrase_time_limit=15)

    # Save WAV (overwrite if exists)
    wav_path = os.path.join(USER_WAV_DIR, f"Q{qnum}_answer.wav")
    with open(wav_path, "wb") as f:
        f.write(audio.get_wav_data())

    # Transcribe with Whisper
    try:
        result = model.transcribe(wav_path, language="en")
        text = result.get("text", "").strip()
    except Exception as e:
        print("Error transcribing:", e)
        text = ""

    print(f"Recorded Answer: {text}")
    print(f"Saved WAV: {wav_path}\n")

    return {
        "question_text": question_text,
        "user_answer": text,
        "user_answer_wav": wav_path
    }

# --- Interview Loop ---
interview_data = []

for idx, question_text in enumerate(questions, start=1):
    print("="*80)
    print(f"Question {idx}: {question_text}\n")
    speak(question_text)

    entry = record_answer(idx, question_text)
    interview_data.append(entry)

    if idx != len(questions):
        choice = input("Proceed to next question? (y/n): ").strip().lower()
        if choice != "y":
            print("Ending interview session early.")
            break

# --- Save answers (overwrite every time) ---
os.makedirs(os.path.dirname(OUTPUT_JSON), exist_ok=True)
with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
    json.dump(interview_data, f, indent=2, ensure_ascii=False)

print(f"\nInterview session completed! Answers saved to {OUTPUT_JSON}")
