
import requests
from typing import List, Dict, Any

class CarbonGod:
    """Core acoustic-classification engine wrapping Hugging Face Audio Models."""
    
    def __init__(self, hf_token: str, model_id: str = "MIT/ast-finetuned-audioset-10-10-0.4593"):
        self.api_url = f"https://huggingface.co{model_id}"
        self.headers = {
            "Authorization": f"Bearer {hf_token}",
            "Content-Type": "audio/wav"
        }

    def analyze_audio(self, audio_bytes: bytes, min_confidence: float = 0.10) -> Dict[str, Any]:
        """Sends raw audio bytes to the acoustic model and returns filtered predictions."""
        response = requests.post(self.api_url, headers=self.headers, data=audio_bytes, timeout=30)
        
        if response.status_code == 503:
            return {"status": "loading", "detail": "Model is warming up, retry in a few seconds."}
            
        response.raise_for_status()
        raw_predictions: List[Dict[str, Any]] = response.json()

        filtered = [
            {"label": item["label"], "confidence": round(item["score"], 4)}
            for item in raw_predictions
            if item.get("score", 0) >= min_confidence
        ]

        return {
            "engine": "carbongod-v1",
            "top_match": filtered[0]["label"] if filtered else "Unknown",
            "predictions": filtered
        }
