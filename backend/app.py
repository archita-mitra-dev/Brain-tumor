import base64, io, os
from contextlib import asynccontextmanager
from functools import lru_cache

import psycopg
from fastapi import FastAPI, File, HTTPException, UploadFile
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

import config
from phase3_data import load_image
from phase4_train import load_model
from phase6_gradcam import explain

COLUMNS = "id, filename, prediction, scores, created_at"


def db():
    return psycopg.connect(os.environ["DATABASE_URL"], row_factory=dict_row)


@asynccontextmanager
async def lifespan(_):
    with db() as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS scans (
            id SERIAL PRIMARY KEY, filename TEXT NOT NULL, prediction TEXT NOT NULL,
            scores JSONB NOT NULL, original BYTEA NOT NULL, heatmap BYTEA NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now())""")
    yield


app = FastAPI(title="Brain MRI reading room", lifespan=lifespan)


@lru_cache
def model():
    return load_model()


def png(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def data_url(blob):
    return "data:image/png;base64," + base64.b64encode(blob).decode()


def full(row):
    row["original"], row["heatmap"] = data_url(row["original"]), data_url(row["heatmap"])
    return row


@app.post("/api/scans")
def create(file: UploadFile = File(...)):
    if not config.MODEL_PATH.exists():
        raise HTTPException(503, "No trained model. Put best_model.pt in outputs/ and try again.")
    data = file.file.read(10 * 1024 * 1024 + 1)
    if len(data) > 10 * 1024 * 1024:
        raise HTTPException(413, "Image is larger than 10 MB.")
    try:
        image = load_image(io.BytesIO(data))
    except OSError:
        raise HTTPException(400, "That file isn't a readable image.")
    image.thumbnail((640, 640))
    scores, overlay = explain(model(), image)
    with db() as conn:
        row = conn.execute(
            "INSERT INTO scans (filename, prediction, scores, original, heatmap) "
            f"VALUES (%s, %s, %s, %s, %s) RETURNING {COLUMNS}, original, heatmap",
            (file.filename or "scan", max(scores, key=scores.get), Jsonb(scores), png(image), png(overlay)),
        ).fetchone()
    return full(row)


@app.get("/api/scans")
def history():
    with db() as conn:
        rows = conn.execute(f"SELECT {COLUMNS}, original FROM scans ORDER BY id DESC LIMIT 24").fetchall()
    for row in rows:
        row["original"] = data_url(row["original"])
    return rows


@app.get("/api/scans/{scan_id}")
def read(scan_id: int):
    with db() as conn:
        row = conn.execute("SELECT * FROM scans WHERE id = %s", (scan_id,)).fetchone()
    if not row:
        raise HTTPException(404, "Scan not found.")
    return full(row)


@app.delete("/api/scans/{scan_id}", status_code=204)
def delete(scan_id: int):
    with db() as conn:
        conn.execute("DELETE FROM scans WHERE id = %s", (scan_id,))
