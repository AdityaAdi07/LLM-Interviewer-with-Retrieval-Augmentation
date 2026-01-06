# LLM Interviewer Backend

## Setup
1. **Navigate to the project root** (the parent directory of `backend`).
   ```bash
   cd ..
   # You should be in "LLM-Interviewer-with-Retrieval-Augmentation"
   ```

2. **Install dependencies**:
   ```bash
   pip install -r backend/requirements.txt
   ```
   *Note: Ensure `ffmpeg` is installed on your system for audio processing.*

## Running the Server
Run the following command from the **project root**:
```bash
python -m uvicorn backend.main:app --reload
```
*The `--reload` flag enables auto-restart on code changes.*

## API Documentation
Once running, visit:
- **Swagger UI**: http://127.0.0.1:8000/docs
- **Health Check**: http://127.0.0.1:8000/debug/health
