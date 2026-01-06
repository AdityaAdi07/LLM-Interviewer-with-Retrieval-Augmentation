from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from .routers import interview, debug

app = FastAPI(
    title="LLM Interviewer Backend",
    description="Backend for the RAG-based Interviewer Application",
    version="1.0.0"
)

# CORS Configuration
origins = [
    "*", # Allow all for development
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include Routers
app.include_router(interview.router)
app.include_router(debug.router)

@app.get("/")
async def root():
    return {"message": "Welcome to the LLM Interviewer API. Documentation at /docs"}
