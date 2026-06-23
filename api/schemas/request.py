from pydantic import BaseModel,Field
from typing import Optional
class AnalysisRequest(BaseModel):
    xray_type: str=Field("panoramic")
    patient_id: Optional[str]=None
    conf_threshold: float=Field(0.30,ge=0.0,le=1.0)
    generate_explanation: bool=True
