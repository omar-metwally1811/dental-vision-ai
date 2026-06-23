import numpy as np, pytest
from src.evaluation.metrics import DentalMetricsCalculator

@pytest.fixture
def calc(): return DentalMetricsCalculator(num_classes=3,class_names=["bg","caries","bone_loss"])

def test_iou_perfect(calc):
    a=np.array([0,1,2,1,0])
    assert calc.compute_iou(a,a,cls=1)==pytest.approx(1.0)

def test_iou_zero(calc):
    assert calc.compute_iou(np.array([0,0,0]),np.array([1,1,1]),cls=1)==pytest.approx(0.0,abs=1e-6)

def test_mean_iou_keys(calc):
    a=np.zeros(100,dtype=int)
    r=calc.compute_mean_iou(a,a)
    assert "mIoU" in r and 0<=r["mIoU"]<=1

def test_classification_metrics_shape(calc):
    y=np.array([0,1,2,0,1,2]); p=np.array([0,1,1,0,2,2])
    df=calc.compute_classification_metrics(y,p)
    assert len(df)==4 and "F1" in df.columns
