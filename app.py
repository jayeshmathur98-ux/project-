
from pathlib import Path

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field


# --------------------------------
# 1. Application Setup
# --------------------------------

BASE_DIR = Path(__file__).resolve().parent

app = FastAPI(
    title="Fake Job Detector API",
    description="AI-powered job fraud detection system",
    version="2.0"
)


# --------------------------------
# 2. Load ML Model
# --------------------------------

MODEL_PATH = BASE_DIR / "model.pkl"

model = joblib.load(MODEL_PATH)


# --------------------------------
# 3. Input Schema
# --------------------------------

class Job(BaseModel):

    title: str
    company_profile: str = ""

    # Supports both old and corrected frontend field names
    description: str = ""
    decscription: str = ""

    requirements: str = ""

    employment_type: str = "unknown"
    required_experience: str = "unknown"
    required_education: str = "unknown"

    telecommuting: int = Field(default=0, ge=0, le=1)
    has_company_logo: int = Field(default=0, ge=0, le=1)
    has_questions: int = Field(default=0, ge=0, le=1)


# --------------------------------
# 4. Home Route
# --------------------------------

@app.get("/")
def home():

    return FileResponse(BASE_DIR / "index.html")


# --------------------------------
# 5. Health Check
# --------------------------------

@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model_loaded": model is not None
    }


# --------------------------------
# 6. Job Prediction
# --------------------------------

@app.post("/predict")
def predict(job: Job):

    try:

        description = job.description or job.decscription

        text = " ".join([
            job.title,
            job.company_profile,
            description,
            job.requirements
        ])

        row = pd.DataFrame([{

            "text": text,

            "employment_type": job.employment_type.strip() or "unknown",

            "required_experience": job.required_experience.strip() or "unknown",

            "required_education": job.required_education.strip() or "unknown",

            "telecommuting": job.telecommuting,

            "has_company_logo": job.has_company_logo,

            "has_questions": job.has_questions

        }])

        # Get fraudulent class index
        classes = list(model.classes_)

        if 1 not in classes:
            raise ValueError("Fraudulent class 1 not found in model")

        fraud_index = classes.index(1)

        # Predict probability
        probability = float(
            model.predict_proba(row)[0][fraud_index]
        )

        prediction = int(probability >= 0.5)

        return {

            "fraudulent": prediction,

            "fradulent": prediction,

            "probability": round(probability, 4),

            "risk_level": (
                "High" if probability >= 0.7
                else "Medium" if probability >= 0.4
                else "Low"
            ),

            "message": (
                "Potentially fraudulent job"
                if prediction == 1
                else "Job classified as legitimate"
            )

        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )
