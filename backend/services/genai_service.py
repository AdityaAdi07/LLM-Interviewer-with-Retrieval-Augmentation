import os
import json
import google.generativeai as genai
from openai import OpenAI
from typing import List, Dict, Any
from ..config import config

class GenAIService:
    def __init__(self):
        # Configure Gemini
        if config.GOOGLE_API_KEY:
            genai.configure(api_key=config.GOOGLE_API_KEY)
        
        # Configure Ollama (via OpenAI client)
        self.ollama_client = OpenAI(
            base_url=config.OLLAMA_BASE_URL,
            api_key=config.OLLAMA_API_KEY
        )
        self.embedding_model = "nomic-embed-text"
        self.generation_model = "llama3.2"

    def get_embedding(self, text: str) -> List[float]:
        try:
            response = self.ollama_client.embeddings.create(
                model=self.embedding_model,
                input=text
            )
            return response.data[0].embedding
        except Exception as e:
            print(f"Error generating embedding: {e}")
            return []

    def generate_questions(self, resume_text: str) -> Dict[str, Any]:
        prompt = f"""
        You are an expert technical interviewer.
        Your task is to analyze the provided resume text thoroughly and generate a comprehensive list of 5 interview questions.

        **Resume:**
        {resume_text}

        **Instructions:**
        1. Generate a mix of technical, project-deep-dive, and behavioral questions.
        2. Base every question directly on the information given in the resume.
        3. For each question, provide a strong, detailed reference answer.
        4. The final output MUST be a valid JSON object with the following structure:
        {{
          "interview_questions": [
            {{
              "id": 1,
              "area": "Project/Skill/Behavioral",
              "question": "Question text...",
              "answer": "Answer text..."
            }}
          ]
        }}
        5. Do not include any explanation or markdown formatting (like ```json), just the raw JSON.
        """

        try:
            response = self.ollama_client.chat.completions.create(
                model=self.generation_model,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant that outputs only valid JSON."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.7,
                response_format={"type": "json_object"}
            )
            
            content = response.choices[0].message.content
            # Clean potential markdown
            if "```json" in content:
                content = content.replace("```json", "").replace("```", "")
            
            print(f"[DEBUG] Ollama Raw Response: {content[:200]}...") # Log start of response
            
            try:
                data = json.loads(content)
            except json.JSONDecodeError:
                print(f"[ERROR] Failed to parse JSON: {content}")
                return {"interview_questions": []}
            
            # Robust Post-Processing for Llama 3.2
            questions = data.get("interview_questions", [])
            valid_questions = []
            
            for idx, q in enumerate(questions):
                # Ensure ID
                if not q.get("id"):
                    q["id"] = idx + 1
                
                # Ensure Question Text
                if not q.get("question"):
                    continue # Skip if no question text
                    
                # Ensure other fields for Pydantic
                if not q.get("area"):
                    q["area"] = "General"
                if not q.get("answer"):
                    q["answer"] = "No reference answer provided."
                    
                # Generate embedding
                if q["answer"] and q["answer"] != "No reference answer provided.":
                    q["answer_embedding"] = self.get_embedding(q["answer"])
                else:
                    q["answer_embedding"] = []
                    
                valid_questions.append(q)
            
            data["interview_questions"] = valid_questions
            return data
            return data
        except Exception as e:
            print(f"Error generating questions with Ollama: {e}")
            # Fallback empty structure
            return {"interview_questions": []}

    def evaluate_answer(self, question: str, reference_answer: str, user_answer: str) -> Dict[str, Any]:
        """
        Evaluates the user's answer against the reference answer using Llama 3.2.
        Returns a detailed JSON analysis with multiple metrics.
        """
        prompt = f"""
        You are an expert technical interviewer evaluating a candidate's answer.
        
        **Question:** {question}
        **Reference/Ideal Answer:** {reference_answer}
        **Candidate's Answer:** {user_answer}

        **Task:**
        Compare the candidate's answer to the reference answer.
        Provide a JSON output with the following fields:
        1. "score": An integer from 0-100 (Overall Grade).
        2. "technical_accuracy": An integer from 0-100 (Correctness of technical concepts).
        3. "communication_clarity": An integer from 0-100 (How clear and concise the answer was).
        4. "feedback_points": A list of 3-4 concise bullet point strings explaining the assessment.
        5. "missing_concepts": A list of key technical concepts/terms missed (if any).
        6. "improved_answer": A concise version of how the candidate SHOULD have answered to get 100%.

        **Output Logic:**
        - If the candidate's answer is "No speech detected" or irrelevant, scores should be < 20.
        - Be strict but fair.
        - Output ONLY valid JSON.
        """

        try:
            response = self.ollama_client.chat.completions.create(
                model=self.generation_model,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant that outputs only valid JSON."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3, 
                response_format={"type": "json_object"}
            )
            
            content = response.choices[0].message.content
            if "```json" in content:
                content = content.replace("```json", "").replace("```", "")
            
            print(f"[DEBUG] Evaluation Response: {content[:200]}...")
            
            return json.loads(content)
        except Exception as e:
            print(f"Error evaluating answer: {e}")
            # Fallback
            return {
                "score": 0,
                "technical_accuracy": 0,
                "communication_clarity": 0,
                "feedback_points": ["Could not evaluate answer."],
                "missing_concepts": [],
                "improved_answer": "N/A"
            }

    def generate_interview_summary(self, answers: List[Any]) -> Dict[str, Any]:
        """
        Generates a comprehensive interview report using Llama 3.2.
        """
        # Prepare the transcript
        transcript = ""
        for i, ans in enumerate(answers):
            transcript += f"Q{i+1}: {ans.question_id} (Score: {ans.final_score})\n"
            transcript += f"Answer: {ans.user_text}\n"
            transcript += f"Feedback: {ans.feedback_points}\n\n"
            
        prompt = f"""
        You are a Senior Technical Recruiter and Hiring Manager.
        Analyze the following interview transcript and provide a structured analytic report.
        
        **Transcript:**
        {transcript}
        
        **Instructions:**
        1. **Executive Summary:** A professional 3-4 sentence summary of the candidate's performance.
        2. **Difficulty Level:** Estimate the overall difficulty of the questions asked (Easy, Medium, Hard, Expert).
        3. **Key Strengths:** List 3-4 best features/strengths demonstrated.
        4. **Areas for Improvement:** List 3-4 specific areas where the candidate needs to improve.
        5. **Improvement Plan:** A concise paragraph suggesting how they can prepare better.
        
        **Output Format:**
        Return ONLY valid JSON with keys: 
        "summary", "difficulty_level", "strengths" (list), "weaknesses" (list), "improvement_plan".
        """
        
        try:
            response = self.ollama_client.chat.completions.create(
                model=self.generation_model,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant that outputs only valid JSON."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.4, 
                response_format={"type": "json_object"}
            )
            
            content = response.choices[0].message.content
            if "```json" in content:
                content = content.replace("```json", "").replace("```", "")
                
            return json.loads(content)
        except Exception as e:
            print(f"Error generating summary: {e}")
            return {
                "summary": "Could not generate summary.",
                "difficulty_level": "N/A",
                "strengths": [],
                "weaknesses": [],
                "improvement_plan": "N/A"
            }

genai_service = GenAIService()
