# Build after phase 4, so outputs/best_model.pt exists
FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY *.py ./
COPY static static
COPY outputs/best_model.pt outputs/best_model.pt
EXPOSE 8000
CMD ["uvicorn", "phase8_app:app", "--host", "0.0.0.0", "--port", "8000"]
