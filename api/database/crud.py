import hashlib, uuid
from sqlalchemy.orm import Session
from sqlalchemy.exc import IntegrityError
from api.database.models import Patient, XrayStudy, AIAnalysis, Detection

def _normalize(patient_id: str) -> str:
    """Lowercase + collapse whitespace so 'Omar 676' == 'omar  676'."""
    return " ".join(patient_id.strip().split()).lower()

def get_or_create_patient(db, patient_id):
    if not patient_id:
        return None
    code = _normalize(patient_id)
    p = db.query(Patient).filter(Patient.patient_code == code).first()
    if not p:
        try:
            p = Patient(patient_code=code)
            db.add(p); db.commit(); db.refresh(p)
        except IntegrityError:
            # Another request inserted it between our SELECT and INSERT — just fetch it
            db.rollback()
            p = db.query(Patient).filter(Patient.patient_code == code).first()
    return p

def create_analysis(db, patient_id, file_id, xray_type, results):
    patient = get_or_create_patient(db, patient_id)

    # Use a unique hash per upload so re-uploading the same file never fails
    unique_hash = hashlib.md5(f"{file_id}-{uuid.uuid4()}".encode()).hexdigest()

    study = XrayStudy(
        patient_id = patient.id if patient else None,
        study_type = xray_type,
        image_path = f"uploads/{file_id}",
        image_hash = unique_hash,
    )
    db.add(study); db.flush()

    analysis = AIAnalysis(
        study_id        = study.id,
        model_name      = "dental_vision",
        model_version   = "1.0.0",
        inference_time_ms = results.get("inference_ms"),
        raw_predictions = results,
        processed_results = results,
        status          = "completed",
    )
    db.add(analysis); db.flush()

    for det in results.get("detections", []):
        bbox = det.get("bbox_xyxy", [0, 0, 0, 0])
        x1, y1, x2, y2 = bbox[0], bbox[1], bbox[2], bbox[3]
        tooth = det.get("tooth_number")
        # tooth_number is Integer — coerce to int or None
        if tooth is not None:
            try: tooth = int(tooth)
            except (ValueError, TypeError): tooth = None
        db.add(Detection(
            analysis_id = analysis.id,
            tooth_number = tooth,
            pathology   = det.get("class_name", "unknown"),
            confidence  = float(det.get("confidence", 0.0)),
            bbox_x = float(x1), bbox_y = float(y1),
            bbox_w = float(x2 - x1), bbox_h = float(y2 - y1),
            severity    = det.get("severity", "detected"),
        ))

    db.commit(); db.refresh(analysis)
    return analysis

def get_analysis(db, analysis_id):
    return db.query(AIAnalysis).filter(AIAnalysis.id == analysis_id).first()
