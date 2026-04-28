from fastapi import FastAPI
from contextlib import asynccontextmanager
from app.api.predict import router
from app.db.session import engine
from app.db.models import Base

@asynccontextmanager
async def lifespan(_: FastAPI):
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    print("Database tables ready!")
    
    yield 
     
    await engine.dispose()
    print("Database connection closed.")

app = FastAPI(
    title="Fraud Detection API",
    description="Real-time credit card fraud detection using ensemble ML",
    version="1.0.0",
    lifespan=lifespan
)

app.include_router(router, prefix="/api/v1")

@app.get("/health")
async def health():
    return {"status": "ok", "model": "fraud-detection-v1"}