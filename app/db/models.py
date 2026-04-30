from sqlalchemy import Column, Integer, Float, Boolean, DateTime
from sqlalchemy.orm import declarative_base
from datetime import datetime, timezone

Base = declarative_base()

class PredictionLog(Base):
    __tablename__ = "prediction_logs"

    id              = Column(Integer, primary_key=True, index=True)
    amount          = Column(Float, nullable=False)
    time            = Column(Float, nullable=False)
    iso_score       = Column(Float, nullable=False)
    xgb_probability = Column(Float, nullable=False)
    final_score     = Column(Float, nullable=False)
    is_fraud        = Column(Boolean, nullable=False)
    velocity_score  = Column(Float, nullable=True)   
    hour_of_day     = Column(Integer, nullable=True)  
    created_at      = Column(DateTime, default=lambda: datetime.now(timezone.utc))