import json
import os

# --- File path ---
output_path = r"transcript/interview_questions.json"
os.makedirs(os.path.dirname(output_path), exist_ok=True)

# --- Add your questions here ---
questions = [
    "In your Plant-Disease-Detection-ML project, you achieved 93% test accuracy using a CNN. Can you elaborate on the architecture of the CNN you designed or chose, and what steps you took in data preprocessing and augmentation to achieve this high accuracy with the PlantVillage dataset?",
    "What challenges did you face while collecting or preprocessing the PlantVillage dataset?",
    "If you had more time, what improvements or optimizations would you make to your model?"
]

# --- Convert to required JSON format ---
data = {
    "interview_questions": [{"question": q} for q in questions]
}

# --- Save to file ---
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(data, f, indent=4, ensure_ascii=False)

print(f"✅ Template JSON created successfully at: {output_path}")
