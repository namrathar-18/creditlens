#!/usr/bin/env bash
# Boot the API, wait for it to answer, then hand the foreground to Streamlit.
set -euo pipefail

uvicorn creditlens.api:app --host 127.0.0.1 --port 8000 --workers 1 &
API_PID=$!

# Stop the whole container if the API dies rather than serving a broken UI.
trap 'kill -TERM "$API_PID" 2>/dev/null || true' EXIT INT TERM

for _ in $(seq 1 40); do
    if python -c "import httpx,sys; sys.exit(0 if httpx.get('http://127.0.0.1:8000/health',timeout=2).json().get('model_loaded') else 1)" 2>/dev/null; then
        echo "API ready"
        break
    fi
    if ! kill -0 "$API_PID" 2>/dev/null; then
        echo "API process exited during startup" >&2
        exit 1
    fi
    sleep 1
done

exec streamlit run app/ui.py \
    --server.port "${PORT:-7860}" \
    --server.address 0.0.0.0 \
    --server.headless true \
    --browser.gatherUsageStats false
