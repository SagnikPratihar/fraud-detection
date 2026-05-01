from fastapi import APIRouter, Depends, BackgroundTasks
from sqlalchemy.ext.asyncio import AsyncSession
from app.schemas.transaction import TransactionInput, PredictionOutput
from app.models.predictor import predictor
from app.db.session import get_db, AsyncSessionLocal
from app.db.models import PredictionLog

router = APIRouter()

async def log_prediction(transaction: TransactionInput, result: dict):
    async with AsyncSessionLocal() as db:
        log = PredictionLog(
            amount          = transaction.amount,
            time            = transaction.time,
            iso_score       = result["iso_score"],
            xgb_probability = result["xgb_probability"],
            final_score     = result["fraud_probability"],
            is_fraud        = result["is_fraud"],
            velocity_score  = result["velocity_score"],
            hour_of_day     = result["hour_of_day"]
        )
        db.add(log)
        await db.commit()

@router.post("/predict", response_model=PredictionOutput)
async def predict(
    transaction: TransactionInput,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db)
):
    result = predictor.predict(transaction.model_dump())
    background_tasks.add_task(log_prediction, transaction, result)
    return result