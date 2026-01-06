# 🤖 AI-Powered Resume-Based Interview Simulator

This project is an end-to-end system that automatically generates interview questions from a resume, conducts a simulated audio interview, and evaluates a candidate's spoken answers using AI. Its intelligence is powered by a **Retrieval-Augmented Generation (RAG)** pipeline, which ensures every question is deeply rooted in the content of the resume.

---

## 💡 The Core Idea: From Words to Meaning with Embeddings

Computers don't understand words like "Java" or "Machine Learning" in the same way humans do. To bridge this gap, we use a concept called **embeddings**.

An embedding is a process that converts a piece of text (a sentence, a paragraph, or a whole document section) into a list of numbers, called a **vector**. This vector is not random; it's a mathematical representation of the text's semantic meaning.



For example:
* The text "Developed a machine learning model in Python" gets converted into a vector like `[0.12, -0.45, 0.67, ...]`.
* A similar phrase, "Created an AI algorithm using Python," will have a very similar vector.
* An unrelated phrase, "Managed social media accounts," will have a very different vector.

By comparing how "close" these vectors are to each other mathematically, a computer can determine how similar the meanings of the original texts are. This is the foundational concept that allows our system to find the most relevant parts of a resume.

---

## ⚙️ The Engine: Our RAG Pipeline Explained

Retrieval-Augmented Generation (RAG) is the advanced process we use to create highly relevant, context-aware questions. Instead of just asking a generic question, RAG allows the AI model (Gemini) to first *retrieve* relevant information from the resume and then *use* that information to *generate* a specific question.

Here’s how our RAG pipeline works step-by-step:

### **1. Retrieval (The "R"): Finding the Right Information**

This is the search phase. The goal is to find the most relevant sections of the resume for a given topic.

* **Parsing and Structuring:** First, the system ingests a PDF resume and breaks it down into logical chunks: **Education**, **Projects**, **Experience**, etc.
* **Creating a Vector Knowledge Base:** Each of these text chunks is converted into a numerical **embedding** using a local AI model (Ollama and `nomic-embed-text`). All these vectors are stored together, creating a searchable "knowledge base" of the resume's meaning.
* **Semantic Search:** Instead of just generating questions randomly, the system internally decides on topics to explore (e.g., "machine learning projects"). It creates an embedding for this topic and then compares it to all the embeddings in the resume's knowledge base. The section with the vector that is mathematically closest (highest **cosine similarity**) is identified as the most relevant context.

### **2. Augmentation (The "A"): Providing Context**

Once the most relevant text from the resume is retrieved (for example, the detailed description of the "Plant Disease Detection" project), it is *augmented* or added to the prompt that will be sent to the main AI model.

The prompt effectively changes from:
"Generate an interview question."
to
"**Using the following text from the candidate's resume:** *'Developed a responsive AI web app for real-time plant disease detection using a CNN with 93% test accuracy...'* **now generate a deep technical interview question about this specific project.**"

### **3. Generation (The "G"): Creating Smart Questions**

This is the final step. The powerful Large Language Model (Gemini Flash) receives the augmented prompt. With this rich, specific context from the resume, it doesn't generate a generic question like "Tell me about your projects." Instead, it generates a highly targeted and insightful question like:

*"You achieved 93% accuracy with a CNN in your Plant Disease Detection project. Can you walk me through the specific layers of your CNN architecture and explain how you addressed the risk of overfitting?"*

This RAG process ensures that every question is directly linked to the candidate's experience, making the interview simulation incredibly realistic and effective.

---

## ✨ Features

* **Automated PDF Parsing**: Extracts and structures text from any PDF resume.
* **Deeply Contextual Questions**: Uses a RAG pipeline to ensure questions are based on the resume's actual content.
* **Local and Private Embeddings**: Leverages Ollama for secure, on-device text embedding.
* **Interactive Audio Interface**: Simulates a real interview with spoken questions and answers.
* **High-Fidelity Transcription**: Uses the robust Whisper model for accurate speech-to-text.
* **Semantic Answer Scoring**: Evaluates answers based on meaning and relevance, not just keywords.

---

## 🛠️ Tech Stack

* **Backend & Scripting**: Python
* **LLM for Question Generation**: Google Gemini Flash
* **Local LLM & Embedding Host**: Ollama
* **Embedding Model**: `nomic-embed-text`
* **Speech-to-Text**: OpenAI Whisper
* **PDF Parsing**: `pdfminer.six`
* **Core Python Libraries**: `google-generativeai`, `openai`, `python-dotenv`, `whisper`, `pydub`, `SpeechRecognition`

---

## 🚀 Setup and Installation

Follow these steps to set up the project on your local machine.

### 1. Clone the Repository
First, download or clone the project repository to your local machine.

### 2. Install Dependencies
It is highly recommended to create and activate a Python virtual environment. Once active, install all required packages from the `requirements.txt` file.

### 3. Set Up Ollama
This project requires a locally running instance of Ollama.
* **Install Ollama**: Download and install the application from its official website.
* **Pull the Embedding Model**: After installing Ollama, run a command in your terminal to download the `nomic-embed-text` model.

### 4. Configure API Keys
The project requires an API key for the Gemini model.
* Create a file named **`.env`** in the project's root directory.
* Inside this file, add your **Google API Key**.
* The `.env` file should also contain the default configuration for your local Ollama server.

---

## Usage

The project is designed to be run as a series of sequential scripts or by executing cells in the provided Jupyter Notebook.

1.  **Place Resume**: Add the candidate's PDF resume to the `resumes/` folder.
2.  **Run the Pipeline**: Execute the project scripts in their logical order. The process will guide you through parsing, embedding, question generation, audio creation, the interactive interview, and finally, the evaluation of your answers.

---

## 📁 File Structure

The project is organized into the following directories to keep inputs, outputs, and scripts separate.resume-based-question-RAG/ ├── resumes/ # Input resumes and generated JSON files ├── audio_questions_wav/ # Generated audio files for questions ├── user_answers_wav/ # Recorded user audio answers ├── transcript/ # Transcribed user answers ├── .env # API keys and configuration (you create this) ├── resume-based-question-RAG.ipynb # Main Jupyter Notebook ├── generate_audio.py # Script to convert questions to audio ├── interview_session_terminal.py # Script to run the interactive interview └── README.md # This file

## 🔮 Future Improvements

* **Web Interface**: Develop a web application using Flask or Streamlit for a more user-friendly experience.
* **Advanced Evaluation**: Enhance the evaluation logic to include keyword matching, fluency scoring, and behavioral trait analysis.
* **Support More Formats**: Add support for `.docx` and other common resume formats.
* **Multi-language Support**: Extend the system to handle resumes and interviews in different languages.
* **Database Integration**: Store user sessions and results in a database like SQLite or PostgreSQL for tracking progress over time.