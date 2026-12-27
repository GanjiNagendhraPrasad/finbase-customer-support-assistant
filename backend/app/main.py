
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from .answer_generator import generate_answer

from .ingestion import ingest_documents
from .vector_store import reset_collection

# Initialize FastAPI application
app = FastAPI(
    title="FinBase Customer Support Assistant",
    description="AI-powered financial customer support using RAG and Gemma 2B",
    version="1.0.0"
)


# CORS configuration
# Allows the HTML frontend to communicate with FastAPI.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:63342",
        "http://127.0.0.1:63342"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)
@app.on_event("startup")
def startup_event():

    print("Starting FinBase document ingestion...")

    reset_collection()
    ingest_documents()

    print("FinBase knowledge base is ready!")

# Request model
class ChatRequest(BaseModel):
    question: str


# Response model
class ChatResponse(BaseModel):
    answer: str
    sources: list


# Home endpoint
@app.get("/")
def home():
    return {
        "message": "Welcome to FinBase Customer Support Assistant",
        "status": "Running"
    }


# Health check endpoint
@app.get("/health")
def health_check():
    return {
        "status": "healthy"
    }


# Chat endpoint
@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):

    question = request.question.strip()

    # Validate empty questions
    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty."
        )

    try:

        # Generate answer using RAG pipeline
        result = generate_answer(question)

        return {
            "answer": result["answer"],
            "sources": result["sources"]
        }

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Unable to process question: {str(error)}"
        )
