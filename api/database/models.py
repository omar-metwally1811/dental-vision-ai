import uuid
from sqlalchemy import Column,String,Integer,Float,Boolean,Date,DateTime,JSON,ForeignKey,Text
from sqlalchemy.orm import relationship,declarative_base
from sqlalchemy.sql import func
Base=declarative_base()
def uid(): return str(uuid.uuid4())
class Patient(Base):
    __tablename__="patients"
    id=Column(String(36),primary_key=True,default=uid)
    patient_code=Column(String(50),unique=True,nullable=False)
    age=Column(Integer); gender=Column(String(10))
    created_at=Column(DateTime(timezone=True),server_default=func.now())
    studies=relationship("XrayStudy",back_populates="patient",cascade="all,delete")
class XrayStudy(Base):
    __tablename__="xray_studies"
    id=Column(String(36),primary_key=True,default=uid)
    patient_id=Column(String(36),ForeignKey("patients.id"))
    study_type=Column(String(20)); image_path=Column(Text,nullable=False)
    image_hash=Column(String(64),unique=True,nullable=False)
    dicom_metadata=Column(JSON); created_at=Column(DateTime(timezone=True),server_default=func.now())
    patient=relationship("Patient",back_populates="studies")
    analyses=relationship("AIAnalysis",back_populates="study",cascade="all,delete")
class AIAnalysis(Base):
    __tablename__="ai_analyses"
    id=Column(String(36),primary_key=True,default=uid)
    study_id=Column(String(36),ForeignKey("xray_studies.id"),nullable=False)
    model_name=Column(String(50),nullable=False); model_version=Column(String(20),nullable=False)
    inference_time_ms=Column(Float); raw_predictions=Column(JSON,nullable=False)
    processed_results=Column(JSON,nullable=False); status=Column(String(20),default="completed")
    created_at=Column(DateTime(timezone=True),server_default=func.now())
    study=relationship("XrayStudy",back_populates="analyses")
    detections=relationship("Detection",back_populates="analysis",cascade="all,delete")
class Detection(Base):
    __tablename__="detections"
    id=Column(String(36),primary_key=True,default=uid)
    analysis_id=Column(String(36),ForeignKey("ai_analyses.id"),nullable=False)
    tooth_number=Column(Integer); pathology=Column(String(50),nullable=False)
    confidence=Column(Float,nullable=False)
    bbox_x=Column(Float); bbox_y=Column(Float); bbox_w=Column(Float); bbox_h=Column(Float)
    severity=Column(String(20)); notes=Column(Text)
    analysis=relationship("AIAnalysis",back_populates="detections")
