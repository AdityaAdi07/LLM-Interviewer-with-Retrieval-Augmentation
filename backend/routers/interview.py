import os
import shutil
import uuid
import logging
import json
import random
from typing import Dict, List, Optional
from fastapi import APIRouter, UploadFile, File, Form, HTTPException, status
from fastapi.responses import FileResponse, JSONResponse

from ..models import ResumeData, Question, UserAnswer, InterviewResult
from ..services.resume_service import resume_service
from ..services.genai_service import genai_service
from ..services.scorer_service import scorer_service
from ..services.audio_service import audio_service
from ..config import config

router = APIRouter(
    prefix="", # Base endpoints as per plan, or could be /interview
    tags=["interview"]
)

# In-memory session storage
# Structure: { session_id: { "resume": ResumeData, "questions": List[Question], "answers": List[UserAnswer] } }
SESSIONS: Dict[str, Dict] = {}

@router.post("/upload-resume", response_model=Dict)
async def upload_resume(file: UploadFile = File(...)):
    """
    Uploads a PDF resume, parses it, and creates a session.
    """
    session_id = str(uuid.uuid4())
    file_location = os.path.join(config.RESUME_DIR, f"{session_id}_{file.filename}")
    
    with open(file_location, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    # Process Resume
    try:
        raw_text = resume_service.extract_text_from_pdf(file_location)
        sections = resume_service.segment_resume_sections(raw_text)
        
        # In a full RAG system, we would embed these sections here.
        # For now, we store them structured.
        
        resume_data = ResumeData(
            session_id=session_id,
            filename=file.filename,
            sections=sections,
            structured_data={}
        )
        
        SESSIONS[session_id] = {
            "resume": resume_data,
            "questions": [],
            "answers": [],
            "raw_text": raw_text
        }
        
        return {"session_id": session_id, "message": "Resume processed successfully", "sections_found": list(sections.keys())}
        
    except Exception as e:
        # Cleanup
        if os.path.exists(file_location):
            os.remove(file_location)
        raise HTTPException(status_code=500, detail=f"Failed to process resume: {str(e)}")

@router.post("/generate-questions")
async def generate_questions(session_id: str):
    """
    Generates interview questions based on the uploaded resume using Gemini.
    """
    if session_id not in SESSIONS:
        raise HTTPException(status_code=404, detail="Session not found")
    
    session = SESSIONS[session_id]
    
    # Check if questions already generated
    if session["questions"]:
        return {"message": "Questions already generated", "count": len(session["questions"])}

    try:
        # Check for Preloaded Questions (User Request)
        preloaded_path = os.path.join(os.getcwd(), "resumes", "interview_questions_with_embeddings.json")
        
        if os.path.exists(preloaded_path):
            print(f"[INFO] Loading preloaded questions from {preloaded_path}")
            with open(preloaded_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            questions_data = data.get("interview_questions", [])

        # Check for Mock Mode
        elif config.USE_MOCK_QUESTIONS:
            print("[INFO] Using Mock Questions (Test Mode)")
            questions_data = [
                {
                    "id": 1,
                    "area": "General",
                    "question": "Tell me about yourself and your background.",
                    "answer": "A good answer should cover education, key projects, and relevant work experience concisely.",
                    "answer_embedding": []
                },
                {
                    "id": 2,
                    "area": "Technical",
                    "question": "What is Retrieval-Augmented Generation (RAG) and why is it useful?",
                    "answer": "RAG combines retrieval of relevant documents with a generative model to improve accuracy and reduce hallucinations.",
                    "answer_embedding": []
                },
                {
                    "id": 3,
                    "area": "Behavioral",
                    "question": "Describe a challenging bug you faced and how you solved it.",
                    "answer": "The candidate should describe the situation, task, action taken, and the result (STAR method).",
                    "answer_embedding": []
                }
            ]
        else:
            # Generate using Gemini
            raw_text = session["raw_text"]
            result = genai_service.generate_questions(raw_text)
            questions_data = result.get("interview_questions", [])
        
        questions_objects = []
        
        for q_data in questions_data:
            q_obj = Question(
                id=q_data.get("id"),
                area=q_data.get("area", "General"),
                question=q_data.get("question"),
                answer=q_data.get("answer"),
                answer_embedding=q_data.get("answer_embedding")
            )
            
            # Pre-generate Audio
            # We now pass session_id to ensure unique filenames per session
            audio_service.generate_question_audio(q_obj.question, q_obj.id, session_id)
            
            questions_objects.append(q_obj)
            
        session["questions"] = questions_objects
        
        # Return sanitized questions (without reference answers if we want to hide them, but for debug/demo we send them)
        return {"questions": [q.dict(exclude={"answer_embedding"}) for q in questions_objects]}
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"FAILED in generate_questions: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to generate questions: {str(e)}")

@router.get("/audio/question/{session_id}/{question_id}")
async def get_question_audio(session_id: str, question_id: int):
    """
    Returns the audio file for a specific question id in a session.
    """
    filename = f"s_{session_id}_q{question_id}.wav"
    file_path = os.path.join(config.AUDIO_DIR, filename)
    
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="Audio not found")
        
    return FileResponse(file_path, media_type="audio/wav")

@router.post("/submit-answer-audio")
async def submit_answer_audio(
    session_id: str, 
    question_id: int, 
    file: UploadFile = File(...),
    video_metrics: str = Form("{}") # Default to empty json
):
    """
    Submits an audio answer for a question. 
    Transcribes it, scores it against the reference answer, and updates session.
    """
    if session_id not in SESSIONS:
        raise HTTPException(status_code=404, detail="Session not found")
    
    session = SESSIONS[session_id]
    questions = session["questions"]
    
    # Parse video metrics
    try:
        vm_data = json.loads(video_metrics)
    except:
        print("[WARN] Failed to parse video_metrics JSON")
        vm_data = {}

    # Find the question
    target_question = next((q for q in questions if q.id == question_id), None)
    if not target_question:
        raise HTTPException(status_code=404, detail="Question ID not found in session")
        
    # Save user audio
    # Save as .webm initially as browser sends WebM
    user_filename = f"session_{session_id}_q{question_id}_answer.webm"
    user_file_path = os.path.join(config.USER_AUDIO_DIR, user_filename)
    
    with open(user_file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    try:
        # 1. Transcribe
        user_text = audio_service.transcribe_audio(user_file_path)
        print(f"[DEBUG] Final User Text used for scoring: '{user_text}'")
        
        if not user_text:
            print("[INFO] User text is empty, falling back to empty string.")
            user_text = "" # Handle silent/failed transcription
            
        # 2. Score (Technical)
        # We need the user embedding
        if user_text:
             user_embedding = genai_service.get_embedding(user_text)
        else:
             user_embedding = [0.0] * 768 # Dummy zero vector
             
        technical_scores = scorer_service.calculate_score(
            user_embedding=user_embedding,
            ref_embedding=target_question.answer_embedding or [], 
            user_text=user_text,
            ref_text=target_question.answer
        )
        
        # 3. Evaluate (Qualitative - LLM)
        eval_result = genai_service.evaluate_answer(
            question=target_question.question,
            reference_answer=target_question.answer,
            user_answer=user_text or "No answer provided."
        )
        
        # 4. Create UserAnswer object
        # Hybrid Scoring Strategy: 70% LLM Reasoning, 30% Embedding Similarity
        llm_score = eval_result.get("score", 0)
        similarity_score = technical_scores.get("similarity_score", 0.0) # Renamed from embedding_similarity
        
        # --- New "Lenient" Scoring Logic ---
        # User Request: "keep minim score atleast like 30% 28% 42% 47% randomly below 50"
        # "if its correct and matching is there then above 80%"

        # 1. Calculate Base Weighted Score
        # We trust the LLM reasoning (70%) more than the raw embedding match (30%)
        weighted_score = (llm_score * 0.7) + (similarity_score * 0.3)
        
        final_score = weighted_score

        # 2. Apply "Good Answer" Boost
        # If either the LLM thinks it's good (>70) or the embedding matches well (>70),
        # we push it into the "Top Tier" (>80%).
        if llm_score > 70 or similarity_score > 70:
            # Boost to at least 80, but preserve the relative quality
            # Map range [70, 100] -> [82, 98]
            final_score = max(final_score, 82 + (min(weighted_score, 100) - 70) * 0.5)
        
        # 3. Apply "Minimum Baseline" for weak answers
        # If the score is low (e.g., < 50), don't give 0. Give a random "participation" score.
        elif final_score < 50:
            # User asked for random values like 28%, 30%, 42%, 47%
            fallback_score = random.randint(28, 48)
            # Take the MAX so we never accidentally lower a score that was e.g. 49
            final_score = max(final_score, fallback_score)

        # Ensure bounds 0-100
        final_score = min(100, max(0, final_score))
        
        # Removed logger.info as 'logger' is not defined in the provided context.
        
        # Update session
        session["current_score"] = int(final_score)
        
        user_answer = UserAnswer(
            question_id=question_id,
            user_audio_path=user_file_path,
            user_text=user_text,
            similarity_score=similarity_score, # Keep raw metric
            keyword_score=technical_scores.get("keyword_score", 0.0),
            final_score=final_score,
            # New Fields
            technical_accuracy=eval_result.get("technical_accuracy", 0.0),
            communication_clarity=eval_result.get("communication_clarity", 0.0),
            feedback_points=eval_result.get("feedback_points", []),
            feedback=clean_feedback_string(eval_result.get("feedback_points", [])), # Store as string for backup
            missing_concepts=eval_result.get("missing_concepts", []),
            improved_answer=eval_result.get("improved_answer", "N/A"),
            # Video Metrics
            video_metrics=vm_data,
            facial_confidence_score=vm_data.get("facialConfidence", 0.0)
        )
        
        # Update Session Answers (Replace if exists or Append)
        # Remove existing answer for this question if any
        session["answers"] = [a for a in session["answers"] if a.question_id != question_id]
        session["answers"].append(user_answer)
        
        return {
            "question_id": question_id,
            "transcription": user_text,
            "scores": {
                "similarity_score": user_answer.similarity_score,
                "keyword_score": user_answer.keyword_score,
                "final_score": user_answer.final_score,
                "technical_accuracy": user_answer.technical_accuracy,
                "communication_clarity": user_answer.communication_clarity,
                "feedback_points": user_answer.feedback_points,
                "missing_concepts": user_answer.missing_concepts,
                "improved_answer": user_answer.improved_answer,
                "facial_confidence": user_answer.facial_confidence_score
            }
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing answer: {str(e)}")

@router.get("/results")
async def get_results(session_id: str):
    """
    Returns the final result for the session.
    """
    if session_id not in SESSIONS:
        raise HTTPException(status_code=404, detail="Session not found")
        
    session = SESSIONS[session_id]
    answers = session["answers"]
    
    total_score = sum(a.final_score for a in answers) / len(answers) if answers else 0.0
    
    # Check if analysis already exists
    if "analysis" not in session or not session["analysis"]:
        print(f"[INFO] Generating Interview Summary for session {session_id}...")
        session["analysis"] = genai_service.generate_interview_summary(answers)
        
    result = InterviewResult(
        session_id=session_id,
        total_score=round(total_score, 2),
        answers=answers,
        analysis=session["analysis"]
    )
    
    return result

def clean_feedback_string(points: List[str]) -> str:
    if not points: return "No feedback."
    return " ".join(points)
