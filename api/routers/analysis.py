import base64,shutil,uuid
from pathlib import Path
from typing import Optional
import cv2
from fastapi import APIRouter,BackgroundTasks,Depends,File,HTTPException,UploadFile
from sqlalchemy.orm import Session
from api.database.connection import get_db
from api.database import crud
from api.schemas.response import AnalysisResponse,DetectionItem,BoneLossResult

router=APIRouter()
UPLOAD_DIR=Path("uploads/"); UPLOAD_DIR.mkdir(exist_ok=True)
_predictor=None

def get_predictor():
    global _predictor
    if _predictor is None:
        import yaml,os
        with open(os.getenv("DEPLOYMENT_CONFIG","configs/deployment_config.yaml")) as f:
            config=yaml.safe_load(f)
        from src.inference.predictor import DentalPredictor
        _predictor=DentalPredictor(config)
    return _predictor

@router.post("/analyze",response_model=AnalysisResponse)
async def analyze_xray(
    background_tasks:BackgroundTasks,
    file:UploadFile=File(...),
    xray_type:str="panoramic",
    patient_id:Optional[str]=None,
    conf_threshold:float=0.30,
    generate_explanation:bool=True,
    db:Session=Depends(get_db),
):
    if Path(file.filename).suffix.lower() not in {".jpg",".jpeg",".png",".dcm",".tiff"}:
        raise HTTPException(400,"Unsupported file type")
    ext=Path(file.filename).suffix.lower()
    file_id=str(uuid.uuid4()); img_path=UPLOAD_DIR/f"{file_id}{ext}"
    with open(img_path,"wb") as f: shutil.copyfileobj(file.file,f)
    try:
        predictor=get_predictor()
        results=predictor.predict(str(img_path),xray_type=xray_type,
                                  conf_threshold=conf_threshold,generate_explanation=generate_explanation)
    except Exception as e:
        img_path.unlink(missing_ok=True); raise HTTPException(500,f"Inference failed: {e}")
    # overlay_b64 is already base64-encoded by the predictor
    overlay_b64 = results.get("explanations", {}).get("overlay_b64")
    record=crud.create_analysis(db,patient_id,file_id,xray_type,results)
    background_tasks.add_task(lambda p:p.unlink(missing_ok=True),img_path)
    bone=results.get("bone_loss_mm",{"max_loss_mm":0.0,"mean_loss_mm":0.0,"severity":"none"})
    return AnalysisResponse(
        analysis_id=str(record.id),status="completed",xray_type=xray_type,
        inference_ms=results["inference_ms"],
        detections=[DetectionItem(**d) for d in results["detections"]],
        bone_loss=BoneLossResult(**bone),explanation_overlay=overlay_b64,
        explanation_summary=results.get("explanations",{}).get("summary"),
        model_versions=results["model_versions"])

@router.get("/analyze/{analysis_id}")
async def get_analysis(analysis_id:str,db:Session=Depends(get_db)):
    r=crud.get_analysis(db,analysis_id)
    if not r: raise HTTPException(404,"Not found")
    return r.processed_results
