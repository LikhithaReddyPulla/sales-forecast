import shutil
from pathlib import Path
from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form, BackgroundTasks
from sqlalchemy.orm import Session

from app.database import get_db
from app.models   import Dataset
from app.schemas.dataset import DatasetOut, DatasetListItem
from app.config   import get_settings
from app.services import data_service as ds

settings = get_settings()
router   = APIRouter(prefix="/api/datasets", tags=["datasets"])


def _process(dataset_id: int):
    from app.database import SessionLocal
    db = SessionLocal()
    try:
        rec = db.query(Dataset).filter(Dataset.id == dataset_id).first()
        if not rec: return
        rec.status = "processing"
        db.commit()

        df        = ds.load_file(rec.filepath)
        col_map   = ds.auto_detect_columns(df)
        stats     = ds.compute_dataset_stats(df, col_map)

        rec.total_rows  = len(df)
        rec.column_map  = col_map
        rec.stores      = stats.get("stores", [])
        rec.products    = stats.get("products", [])
        rec.date_range  = stats.get("date_range", {})
        rec.stats       = stats
        rec.status      = "ready"
        db.commit()
    except Exception as e:
        rec.status    = "error"
        rec.error_msg = str(e)
        db.commit()
    finally:
        db.close()


@router.post("", response_model=DatasetOut, status_code=201)
async def upload(
    bg:   BackgroundTasks,
    file: UploadFile = File(...),
    name: str        = Form(default=""),
    db:   Session    = Depends(get_db),
):
    if not file.filename.endswith((".csv",".xlsx",".xls")):
        raise HTTPException(400, "Only CSV/Excel files supported")
    content = await file.read()
    if len(content) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(413, f"File exceeds {settings.max_upload_mb}MB")

    dest = settings.upload_path / file.filename
    i = 1
    while dest.exists():
        stem, ext = Path(file.filename).stem, Path(file.filename).suffix
        dest = settings.upload_path / f"{stem}_{i}{ext}"
        i += 1

    with open(dest, "wb") as f:
        f.write(content)

    rec = Dataset(
        name=name or Path(file.filename).stem,
        filename=file.filename,
        filepath=str(dest),
        file_size_kb=round(len(content)/1024, 2),
        status="uploaded",
    )
    db.add(rec); db.commit(); db.refresh(rec)
    bg.add_task(_process, rec.id)
    return rec


@router.get("", response_model=List[DatasetListItem])
def list_datasets(db: Session = Depends(get_db)):
    return db.query(Dataset).order_by(Dataset.created_at.desc()).all()


@router.get("/{dataset_id}", response_model=DatasetOut)
def get_dataset(dataset_id: int, db: Session = Depends(get_db)):
    rec = db.query(Dataset).filter(Dataset.id == dataset_id).first()
    if not rec: raise HTTPException(404, "Dataset not found")
    return rec


@router.delete("/{dataset_id}", status_code=204)
def delete_dataset(dataset_id: int, db: Session = Depends(get_db)):
    rec = db.query(Dataset).filter(Dataset.id == dataset_id).first()
    if not rec: raise HTTPException(404, "Dataset not found")
    try: Path(rec.filepath).unlink(missing_ok=True)
    except: pass
    db.delete(rec); db.commit()