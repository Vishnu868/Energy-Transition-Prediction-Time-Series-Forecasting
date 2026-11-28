"""POST /api/upload - store a CSV and return a summary of the cleaned 1-minute series."""
import os
import uuid

from fastapi import APIRouter, File, HTTPException, UploadFile

import config
from services.preprocessor import preprocess, read_csv_any, summary

router = APIRouter()
MAX_BYTES = 50 * 1024 * 1024


@router.post("/api/upload")
async def upload(file: UploadFile = File(...)):
    raw = await file.read()
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "file larger than 50 MB")
    try:
        df = preprocess(read_csv_any(raw))
    except Exception as e:
        raise HTTPException(400, f"could not parse CSV: {e}")
    os.makedirs(config.UPLOAD_DIR, exist_ok=True)
    file_id = uuid.uuid4().hex
    with open(os.path.join(config.UPLOAD_DIR, f"{file_id}.csv"), "wb") as f:
        f.write(raw)
    return {"file_id": file_id, "filename": file.filename, **summary(df)}
