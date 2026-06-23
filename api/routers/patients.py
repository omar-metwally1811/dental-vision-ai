from fastapi import APIRouter,Depends,HTTPException
from sqlalchemy.orm import Session
from api.database.connection import get_db
from api.database.models import Patient
router=APIRouter()
@router.get("/patients")
async def list_patients(db:Session=Depends(get_db)):
    return [{"id":str(p.id),"patient_code":p.patient_code,"age":p.age} for p in db.query(Patient).all()]
@router.get("/patients/{code}/analyses")
async def get_patient_analyses(code:str,db:Session=Depends(get_db)):
    p=db.query(Patient).filter(Patient.patient_code==code).first()
    if not p: raise HTTPException(404,"Patient not found")
    return {"patient_code":code,"analyses":[
        {"analysis_id":str(a.id),"study_type":s.study_type,"created_at":str(a.created_at),"inference_ms":a.inference_time_ms}
        for s in p.studies for a in s.analyses]}
