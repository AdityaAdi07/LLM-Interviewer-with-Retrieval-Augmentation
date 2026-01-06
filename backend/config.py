import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
    OLLAMA_API_KEY = os.getenv("OLLAMA_API_KEY", "ollama")
    GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
    
    # Paths (relative to backend execution)
    RESUME_DIR = "resumes"
    TRANSCRIPT_DIR = "transcript"
    AUDIO_DIR = "audio_questions_wav"
    USER_AUDIO_DIR = "user_answers_wav"
    
    # Create dirs if they don't exist
    for directory in [RESUME_DIR, TRANSCRIPT_DIR, AUDIO_DIR, USER_AUDIO_DIR]:
        os.makedirs(directory, exist_ok=True)
    
    # Testing Flags
    USE_MOCK_QUESTIONS = True

config = Config()
