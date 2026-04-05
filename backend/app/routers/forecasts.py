import traceback
from typing import List
from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks
from sqlalchemy.orm import Session

from app.database import get_db
from app.models   import Dataset, ForecastJob
from app.schemas.forecast import ForecastRequest, ForecastJobOut, ForecastJobList
from app.services import data_service as ds, forecast_service as fs

router = APIRouter(prefix="/api/forecasts", tags=["forecasts"])


def _run_job(job_id: int):
    from app.database import SessionLocal
    db = SessionLocal()
    try:
        job = db.query(ForecastJob).filter(ForecastJob.id == job_id).first()
        rec = db.query(Dataset).filter(Dataset.id == job.dataset_id).first()
        if not job or not rec: return

        job.status = "training"
        db.commit()

        df_raw  = ds.load_file(rec.filepath)
        col_map = rec.column_map or ds.auto_detect_columns(df_raw)

        store_ids   = job.store_ids   or (rec.stores   or [None])
        product_ids = job.product_ids or [None]

        all_results = {}
        all_metrics = {}
        all_fi      = []
        best_time   = 0.0

        for sid in store_ids:
            for pid in product_ids:
                key = f"{sid or 'ALL'}__{pid or 'ALL'}"
                try:
                    ts = ds.prepare_timeseries(df_raw, col_map, sid, pid, job.freq)
                    if len(ts) < 10:
                        all_results[key] = {"error": "Too few rows"}
                        continue
                    result = fs.run_forecast(
                        ts, job.algorithm, job.horizon_days,
                        job.freq, job.hyperparams
                    )
                    all_results[key] = result
                    all_metrics[key] = result.get("metrics", {})
                    best_time        = max(best_time, result.get("training_time_s", 0))
                    if "feature_importance" in result and not all_fi:
                        all_fi = result["feature_importance"]
                except Exception as e:
                    all_results[key] = {"error": str(e)}

        # Aggregate metrics across stores
        agg = {}
        for v in all_metrics.values():
            for metric, val in v.items():
                agg.setdefault(metric, []).append(val)
        agg_mean = {k: round(sum(v)/len(v),4) for k,v in agg.items() if v}

        job.results            = all_results
        job.metrics            = {"aggregate": agg_mean, "per_store": all_metrics}
        job.feature_importance = all_fi
        job.training_time_s    = round(best_time, 2)
        job.status             = "completed"
        db.commit()

    except Exception as e:
        job.status    = "failed"
        job.error_msg = f"{e}\n{traceback.format_exc()[:400]}"
        db.commit()
    finally:
        db.close()


@router.post("", status_code=202)
def create_forecast(req: ForecastRequest, bg: BackgroundTasks, db: Session = Depends(get_db)):
    rec = db.query(Dataset).filter(Dataset.id == req.dataset_id).first()
    if not rec: raise HTTPException(404, "Dataset not found")
    if rec.status != "ready": raise HTTPException(400, f"Dataset not ready (status: {rec.status})")

    name = req.name or f"{req.algorithm.upper()} – {rec.name} – {req.horizon_days}d"
    job = ForecastJob(
        dataset_id  = req.dataset_id,
        name        = name,
        algorithm   = req.algorithm,
        store_ids   = req.store_ids,
        product_ids = req.product_ids,
        horizon_days= req.horizon_days,
        freq        = req.freq,
        hyperparams = req.hyperparams,
        status      = "pending",
    )
    db.add(job); db.commit(); db.refresh(job)
    bg.add_task(_run_job, job.id)
    return {"job_id": job.id, "status": "queued"}


@router.get("", response_model=List[ForecastJobList])
def list_jobs(db: Session = Depends(get_db)):
    return db.query(ForecastJob).order_by(ForecastJob.created_at.desc()).all()


@router.get("/{job_id}", response_model=ForecastJobOut)
def get_job(job_id: int, db: Session = Depends(get_db)):
    job = db.query(ForecastJob).filter(ForecastJob.id == job_id).first()
    if not job: raise HTTPException(404, "Forecast job not found")
    return job


@router.get("/{job_id}/status")
def get_status(job_id: int, db: Session = Depends(get_db)):
    job = db.query(ForecastJob).filter(ForecastJob.id == job_id).first()
    if not job: raise HTTPException(404, "Not found")
    return {"job_id": job_id, "status": job.status, "error_msg": job.error_msg,
            "metrics": job.metrics, "training_time_s": job.training_time_s}


@router.delete("/{job_id}", status_code=204)
def delete_job(job_id: int, db: Session = Depends(get_db)):
    job = db.query(ForecastJob).filter(ForecastJob.id == job_id).first()
    if not job: raise HTTPException(404, "Not found")
    db.delete(job); db.commit()