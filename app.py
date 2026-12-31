import os
from fastapi import FastAPI, UploadFile, File, HTTPException
from carbongod import CarbonGod

app = FastAPI(title="CarbonGod Acoustic API")

HF_TOKEN = os.getenv("HF_TOKEN", "")
carbongod_engine = CarbonGod(hf_token=HF_TOKEN)

@app.get("/")
def health_check():
    return {"status": "online", "engine": "carbongod-v1"}

@app.post("/api/carbongod/classify")
async def classify_sound(file: UploadFile = File(...), min_confidence: float = 0.15):
    if not file.filename.lower().endswith((".wav", ".flac", ".mp3")):
        raise HTTPException(status_code=400, detail="Unsupported audio format. Use WAV, FLAC, or MP3.")
    
    try:
        audio_data = await file.read()
        result = carbongod_engine.analyze_audio(audio_data, min_confidence=min_confidence)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"CarbonGod processing error: {str(e)}")

