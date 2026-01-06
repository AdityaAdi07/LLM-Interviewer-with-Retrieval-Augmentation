import numpy as np
import re
from typing import List

class ScorerService:
    def cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        v1 = np.array(vec1)
        v2 = np.array(vec2)
        if np.linalg.norm(v1) == 0 or np.linalg.norm(v2) == 0:
            return 0.0
        return float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))

    def extract_keywords(self, text: str, top_n: int = 20) -> List[str]:
        # Simple stopword list
        stopwords = set(["the", "and", "a", "of", "to", "in", "for", "with", "is", "on", "that", "this", "as", "it", "can", "be", "are", "an"])
        text = re.sub(r"[^\w\s]", "", text.lower())
        words = text.split()
        keywords = [w for w in words if w not in stopwords]
        # Return unique keywords preserving order roughly
        return list(dict.fromkeys(keywords))[:top_n]

    def calculate_score(self, user_embedding: List[float], ref_embedding: List[float], user_text: str, ref_text: str):
        # 1. Semantic Score
        sem_score = self.cosine_similarity(user_embedding, ref_embedding)
        
        # 2. Keyword Score
        ref_keywords = self.extract_keywords(ref_text)
        user_words = set(re.sub(r"[^\w\s]", "", user_text.lower()).split())
        
        if ref_keywords:
            coverage = sum(1 for kw in ref_keywords if kw in user_words) / len(ref_keywords)
        else:
            coverage = 0.0
            
        # 3. Final Weighted Score (70% Semantic, 30% Keyword)
        # We also apply a small leniency boost if semantic score is decent (>0.5)
        leniency_boost = 5.0 if sem_score > 0.5 else 0.0
        
        final_score = (sem_score * 0.70 + coverage * 0.30) * 100 + leniency_boost
        final_score = min(100.0, final_score) # Cap at 100
        
        return {
            "similarity_score": round(sem_score * 100, 2),
            "keyword_score": round(coverage * 100, 2),
            "final_score": round(final_score, 2),
            "reasoning": (
                f"Your answer has a {round(sem_score * 100)}% semantic match prioritization (70% weight), "
                f"meaning the core concept is {'accurate' if sem_score > 0.7 else 'somewhat aligned' if sem_score > 0.4 else 'unclear'}. "
                f"You also covered {round(coverage * 100)}% of the expected keywords (30% weight)."
            )
        }

scorer_service = ScorerService()
