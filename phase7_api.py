"""Phase 7: serve the model. Run: uvicorn phase7_api:app --reload"""
import io

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import UnidentifiedImageError

import config
from phase3_data import build_transform, load_image
from phase4_train import DEVICE, load_model

app = FastAPI(title="Brain MRI classifier (research demo, not for diagnosis)")
model = load_model()
transform = build_transform()


MAX_BYTES = 10 * 1024 * 1024


def read_upload(file):
    """Validate an upload and return it as a cropped RGB image."""
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="Image is larger than 10 MB")
    try:
        return load_image(io.BytesIO(data))
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="Not a readable image")


@app.post("/predict")
def predict(file: UploadFile = File(...)):
    image = read_upload(file)
    with torch.no_grad():
        probs = model(transform(image).unsqueeze(0).to(DEVICE)).softmax(1)[0].tolist()
    scores = dict(zip(config.CLASSES, probs))
    return {"prediction": max(scores, key=scores.get), "scores": scores}
