# CreditLens — single image running the FastAPI service and the Streamlit console.
# Hugging Face Spaces exposes exactly one port (7860), so Streamlit is the public
# surface and the API listens on 8000 inside the container.
# 3.14 is not incidental: scikit-learn 1.9 / xgboost 3.3 / numpy 2.4 publish
# cp314 wheels only, and artifacts/model.joblib is unpickled against them.
# Pinning the interpreter here is what makes the image reproducible.
FROM python:3.14-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    CREDITLENS_API=http://127.0.0.1:8000

WORKDIR /app

# Serving dependencies only — training pulls in Optuna/MLflow and is done offline.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml .
COPY src/ ./src/
COPY app/ ./app/
COPY artifacts/ ./artifacts/
RUN pip install --no-cache-dir --no-deps -e .

# Streamlit writes runtime state; Spaces runs as a non-root user.
RUN mkdir -p /app/.streamlit && chmod -R 777 /app
ENV HOME=/app \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

EXPOSE 7860

COPY start.sh .
RUN chmod +x start.sh

HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
    CMD python -c "import httpx,sys; sys.exit(0 if httpx.get('http://127.0.0.1:8000/health',timeout=4).json().get('model_loaded') else 1)"

CMD ["./start.sh"]
