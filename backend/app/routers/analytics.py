from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.database import get_db
from app.models   import Dataset, ForecastJob

router = APIRouter(prefix="/api/analytics", tags=["analytics"])


@router.get("/overview")
def overview(db: Session = Depends(get_db)):
    datasets  = db.query(Dataset).count()
    completed = db.query(ForecastJob).filter(ForecastJob.status=="completed").count()
    pending   = db.query(ForecastJob).filter(ForecastJob.status.in_(["pending","training"])).count()

    best = (db.query(ForecastJob)
              .filter(ForecastJob.status=="completed")
              .all())
    best_mape = None
    best_name = None
    for j in best:
        if j.metrics and j.metrics.get("aggregate",{}).get("MAPE") is not None:
            m = j.metrics["aggregate"]["MAPE"]
            if best_mape is None or m < best_mape:
                best_mape = m
                best_name = j.name

    recent = db.query(ForecastJob).order_by(ForecastJob.created_at.desc()).limit(5).all()

    return {
        "total_datasets":   datasets,
        "completed_forecasts": completed,
        "pending_jobs":     pending,
        "best_mape":        best_mape,
        "best_model_name":  best_name,
        "recent_jobs": [
            {"id":j.id,"name":j.name,"algorithm":j.algorithm,
             "status":j.status,"created_at":str(j.created_at)}
            for j in recent
        ],
    }