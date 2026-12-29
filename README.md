# Lightbox: brain MRI classifier

Classes: glioma, meningioma, notumor, pituitary. React + Vite frontend, FastAPI backend,
PostgreSQL, Docker. The dataset is expected in `data/` and is kept out of version control.
Research demo, not for diagnosis. Don't upload real patient data.

## Run
1. Install Docker Desktop and start it.
2. Windows: double-click `run.bat`. macOS/Linux: `sh run.sh`.
3. Open http://localhost:3000.

The zip has no trained model, so the first run trains one (needs internet, and can take
several hours on a CPU). Later runs start straight away.
Stop with Ctrl+C, then `docker compose down`. `docker compose down -v` also erases scan history.

## Faster: train on a free Colab GPU
Open `colab_train.ipynb` in Google Colab, select a GPU runtime and run the cells.
Put the downloaded `best_model.pt` in `outputs/`, delete `outputs/.training` if it exists,
then use `run.bat` or `run.sh`.

## Without Docker
    pip install -r requirements.txt
    python phase1_audit.py
    python phase2_split.py
    python phase4_train.py
    python phase5_evaluate.py
    uvicorn phase8_app:app

Open http://localhost:8000. This is the simple page, without scan history.

## Other commands (after training)
- Heatmap for one image: `python phase6_gradcam.py scan.jpg`
- Tests: `pip install -r requirements-dev.txt && pytest -q`
- Single-container image of the simple page: `docker build -t brain-mri .`

## Limitations
- Only pixel-identical duplicates are removed. Near-duplicates may remain.
- No patient IDs, so one patient's slices may be in both train and test.
- Results on this dataset don't show clinical performance.
