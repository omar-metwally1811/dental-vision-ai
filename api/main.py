import logging,os,time
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from api.routers import analysis,patients,reports
from api.middleware.logging import RequestLoggingMiddleware
from api.database.connection import engine
from api.database.models import Base

logging.basicConfig(level=logging.INFO,format="%(asctime)s | %(name)s | %(levelname)s | %(message)s")
Base.metadata.create_all(bind=engine)

app=FastAPI(title="DentalVision AI API",version="1.0.0",docs_url="/docs",redoc_url="/redoc")
app.add_middleware(CORSMiddleware,allow_origins=["*"],allow_methods=["*"],allow_headers=["*"])
app.add_middleware(GZipMiddleware,minimum_size=1000)
app.add_middleware(RequestLoggingMiddleware)
app.include_router(analysis.router,prefix="/api/v1",tags=["Analysis"])
app.include_router(patients.router,prefix="/api/v1",tags=["Patients"])
app.include_router(reports.router, prefix="/api/v1",tags=["Reports"])

@app.get("/health",tags=["System"])
async def health(): return {"status":"healthy","timestamp":time.time(),"version":"1.0.0"}

if __name__=="__main__":
    uvicorn.run("api.main:app",host=os.getenv("API_HOST","0.0.0.0"),
                port=int(os.getenv("API_PORT",8000)),reload=True)
