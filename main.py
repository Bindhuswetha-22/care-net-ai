from dotenv import load_dotenv
load_dotenv()   # 🔑 MUST be at the top

from fastapi import FastAPI
from pydantic import BaseModel
from src.utils import predict_disease
from src.rag_agent import ask_health_question

app = FastAPI(title="CARE-NET AI - Rural Health Assistant")

# -------- Request Schemas --------
class SymptomRequest(BaseModel):
    symptoms: list[str]

class QuestionRequest(BaseModel):
    question: str

# -------- Routes --------
@app.get("/")
def home():
    return {"message": "Welcome to CARE-NET AI - Rural Health Awareness Assistant"}

@app.post("/predict_disease")
def predict(req: SymptomRequest):
    disease = predict_disease(req.symptoms)
    return {"predicted_disease": disease, "advice": "Please consult a healthcare professional."}

@app.post("/ask_health")
def ask_question(req: QuestionRequest):
    answer = ask_health_question(req.question)
    return {"answer": answer}
