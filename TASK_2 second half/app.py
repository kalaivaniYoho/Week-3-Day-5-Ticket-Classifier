import joblib
from pathlib import Path
from fastapi import FastAPI
from pydantic import BaseModel, field_validator

app = FastAPI()

folder = Path(__file__).resolve().parent.parent / "TASK_2 first half"

category_model = joblib.load(folder / "category_model.joblib")
priority_model = joblib.load(folder / "priority_model.joblib")

class Ticket(BaseModel):
    text: str

    @field_validator("text")
    @classmethod
    def check_text(cls, text):
        if not text.strip():
            raise ValueError("Text cannot be empty")
        return text.strip().lower()

def classify(text):
    return {
        "category": category_model.predict([text])[0],
        "priority": priority_model.predict([text])[0],
        "confidence": round(float(category_model.predict_proba([text]).max()), 4)
    }

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(ticket: Ticket):
    return classify(ticket.text)

@app.post("/predict-batch")
def predict_batch(tickets: list[Ticket]):
    return [classify(ticket.text) for ticket in tickets]
