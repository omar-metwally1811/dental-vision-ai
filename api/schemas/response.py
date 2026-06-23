from pydantic import BaseModel,Field
from typing import List,Optional,Dict
from datetime import datetime
class DetectionItem(BaseModel):
    tooth_number: Optional[int]=None; class_name: str
    confidence: float; bbox_xyxy: List[float]; severity: Optional[str]=None
class BoneLossResult(BaseModel):
    max_loss_mm: float; mean_loss_mm: float; severity: str
class AnalysisResponse(BaseModel):
    analysis_id: str; status: str; xray_type: str; inference_ms: float
    detections: List[DetectionItem]; bone_loss: BoneLossResult
    explanation_overlay: Optional[str]=None; explanation_summary: Optional[str]=None
    model_versions: Dict[str,str]; created_at: datetime=Field(default_factory=datetime.now)
    class Config: json_encoders={datetime:lambda v:v.isoformat()}
