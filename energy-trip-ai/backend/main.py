"""EnergyTripAI API.

    cd energy-trip-ai/backend && uvicorn main:app --port 8000
    # dashboard: http://localhost:8000/   (API docs: http://localhost:8000/docs)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fastapi import FastAPI  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

import config  # noqa: E402
from routes.predict import router as predict_router  # noqa: E402
from routes.upload import router as upload_router  # noqa: E402

app = FastAPI(title="EnergyTripAI", version="2.0",
              description="Early power-trip prediction: LSTM forecaster + Bi-LSTM-attention classifier.")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.include_router(upload_router)
app.include_router(predict_router)


@app.get("/health")
def health():
    models = {m: os.path.exists(os.path.join(config.MODEL_DIR, f"{m}.pt")) for m in ("forecaster", "classifier")}
    return {"status": "ok" if all(models.values()) else "models missing", "models": models}


if os.path.isdir(config.FRONTEND_DIR):
    app.mount("/", StaticFiles(directory=config.FRONTEND_DIR, html=True), name="frontend")
