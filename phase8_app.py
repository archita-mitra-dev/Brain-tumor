"""Phase 8: web page with prediction and heatmap. Run: uvicorn phase8_app:app"""
import base64
import io
from pathlib import Path

from fastapi import File, UploadFile
from fastapi.responses import FileResponse

from phase6_gradcam import explain
from phase7_api import app, model, read_upload

PAGE = Path(__file__).parent / "static" / "index.html"


@app.get("/")
def home():
    return FileResponse(PAGE)


@app.post("/explain")
def explain_scan(file: UploadFile = File(...)):
    scores, overlay = explain(model, read_upload(file))
    buffer = io.BytesIO()
    overlay.save(buffer, format="PNG")
    return {
        "prediction": max(scores, key=scores.get),
        "scores": scores,
        "heatmap": "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode(),
    }
