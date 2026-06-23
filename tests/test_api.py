import numpy as np, cv2, pytest
from unittest.mock import MagicMock, patch

MOCK_RESULT={
    "detections":[{"tooth_number":16,"class_name":"caries_dentin","confidence":0.85,
                   "bbox_xyxy":[100,100,150,160],"severity":"moderate"}],
    "segmentation_mask":[],"bone_loss_mm":{"max_loss_mm":2.5,"mean_loss_mm":1.2,"severity":"mild"},
    "explanations":{"summary":"Test"},"inference_ms":32.0,"xray_type":"panoramic",
    "model_versions":{"detector":"v1","segmenter":"v1"}}

@pytest.fixture
def client():
    with patch("api.routers.analysis.get_predictor") as mock:
        mp=MagicMock(); mp.predict.return_value=MOCK_RESULT; mock.return_value=lambda:mp
        from fastapi.testclient import TestClient
        from api.main import app
        yield TestClient(app)

def test_health(client):
    r=client.get("/health"); assert r.status_code==200 and r.json()["status"]=="healthy"

def test_docs(client):
    assert client.get("/docs").status_code==200
