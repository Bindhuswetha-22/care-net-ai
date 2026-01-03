from fastapi import FastAPI
from pydantic import BaseModel
import asyncio
from concurrent.futures import ThreadPoolExecutor
from src.rag_agent import ask_health_question

app = FastAPI(title="CARE-NET AI")

# Thread pool for running blocking LLM/vectorstore calls
executor = ThreadPoolExecutor(max_workers=4)

class QuestionRequest(BaseModel):
    question: str

@app.get("/")
async def root():
    return {"message": "Welcome to CARE-NET AI - Rural Health Awareness Assistant"}

@app.post("/ask_health")
async def ask_health(req: QuestionRequest):
    """Async wrapper for the synchronous ask_health_question function"""
    loop = asyncio.get_event_loop()
    answer = await loop.run_in_executor(executor, ask_health_question, req.question)
    return {"answer": answer}
