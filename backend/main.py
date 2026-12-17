import base64
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel

from pan_engine import PANInferenceEngine
from sef_engine import SEFInferenceEngine

app = FastAPI(title="Skeletal Maturation Clinical Console API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

sef_engine = SEFInferenceEngine()
pan_engine = PANInferenceEngine()


class AnalyzeRequest(BaseModel):
    modality: str = "SEF"  # "SEF" or "PAN"
    image_b64: Optional[str] = None
    filename: str = ""
    patient_id: Optional[str] = None
    age_months: Optional[float] = None
    gender: Optional[int] = None  # 0: Female, 1: Male


@app.get("/api/health")
def health():
    return {
        "ok": True,
        "sef": sef_engine.status(),
        "pan": pan_engine.status(),
    }


@app.get("/api/samples")
def list_samples():
    return {"sef": sef_engine.list_samples(limit=9)}


@app.get("/api/patient-demographics/{modality}/{patient_id}")
def get_patient_demographics(modality: str, patient_id: str):
    """Returns ONLY age (months) and sex for UI auto-fill. NEVER returns any stage label."""
    mod = modality.strip().upper()
    engine = sef_engine if mod == "SEF" else pan_engine
    info = engine.get_demographics_only(patient_id)
    if not info:
        return {"found": False, "age_months": None, "gender": None}
    return {
        "found": True,
        "patient_id": info["patient_id"],
        "age_months": info["age_months"],
        "gender": info["gender"],
        "gender_label": info["gender_label"],
    }


@app.get("/api/sample-image/{patient_id}")
def get_sample_image(patient_id: str):
    try:
        img_bytes, _ = sef_engine.load_sample_bytes(patient_id)
        return Response(content=img_bytes, media_type="image/jpeg")
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/analyze")
def analyze_radiograph(req: AnalyzeRequest):
    mod = req.modality.strip().upper()
    if mod not in ("SEF", "PAN"):
        raise HTTPException(status_code=400, detail="Modality must be 'SEF' or 'PAN'.")

    try:
        if req.image_b64:
            raw_b64 = req.image_b64.split(",", 1)[1] if "," in req.image_b64 else req.image_b64
            image_bytes = base64.b64decode(raw_b64)
            filename = req.filename or "uploaded.jpg"
        elif mod == "SEF" and req.patient_id:
            image_bytes, filename = sef_engine.load_sample_bytes(req.patient_id)
        else:
            raise HTTPException(status_code=400, detail="Please upload a radiograph or select a sample case.")

        engine = sef_engine if mod == "SEF" else pan_engine
        return engine.analyze(
            image_bytes=image_bytes,
            filename=filename,
            patient_id=req.patient_id,
            age_months=req.age_months,
            gender=req.gender,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference error: {exc}") from exc


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)
