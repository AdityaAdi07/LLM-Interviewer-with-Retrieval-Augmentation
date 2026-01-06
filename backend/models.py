from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any

class ResumeSection(BaseModel):
    section_name: str
    content: str
    embedding: Optional[List[float]] = None

class ResumeData(BaseModel):
    session_id: str
    filename: str
    sections: Dict[str, str] # Simply key-value for easy access
    structured_data: Dict[str, Any] # Full nested structure if needed

class Question(BaseModel):
    id: int
    area: str
    question: str
    answer: str # Reference answer
    answer_embedding: Optional[List[float]] = None

class QuestionList(BaseModel):
    interview_questions: List[Question]

class UserAnswer(BaseModel):
    question_id: int
    user_audio_path: Optional[str] = None
    user_text: str
    similarity_score: float = 0.0
    keyword_score: float = 0.0
    final_score: float = 0.0
    feedback: Optional[str] = None # Keeping for legacy/summary
    feedback_points: Optional[List[str]] = None
    technical_accuracy: float = 0.0
    communication_clarity: float = 0.0
    missing_concepts: Optional[List[str]] = None
    missing_concepts: Optional[List[str]] = None
    improved_answer: Optional[str] = None
    video_metrics: Optional[Dict[str, Any]] = None
    facial_confidence_score: float = 0.0

class InterviewResult(BaseModel):
    session_id: str
    total_score: float
    answers: List[UserAnswer]
    analysis: Optional[Dict[str, Any]] = None
