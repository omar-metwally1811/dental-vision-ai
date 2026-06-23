from fastapi import APIRouter,Depends,HTTPException
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session
from api.database.connection import get_db
from api.database.models import AIAnalysis
router=APIRouter()
@router.get("/reports/{analysis_id}")
async def download_report(analysis_id:str,db:Session=Depends(get_db)):
    r=db.query(AIAnalysis).filter(AIAnalysis.id==analysis_id).first()
    if not r: raise HTTPException(404,"Not found")
    return JSONResponse(content=r.processed_results,
        headers={"Content-Disposition":f"attachment; filename=report_{analysis_id[:8]}.json"})
