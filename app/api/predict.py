from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession
from app.schemas.transaction import TransactionInput, PredictionOutput
from app.models.predictor import predictor
from app.db.session import get_db
from app.db.models import PredictionLog

router = APIRouter()

@router.post("/predict", response_model=PredictionOutput)
async def predict(transaction: TransactionInput, db: AsyncSession = Depends(get_db)):
    
    result = predictor.predict(transaction.model_dump())

    log = PredictionLog(
        amount          = transaction.amount,
        time            = transaction.time,
        iso_score       = result["iso_score"],
        xgb_probability = result["xgb_probability"],
        final_score     = result["fraud_probability"],
        is_fraud        = result["is_fraud"]
    )
    db.add(log)
    await db.commit()

    return result