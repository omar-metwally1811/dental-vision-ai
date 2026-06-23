import torch, pytest
from src.models.unet import DentalUNet
from src.models.efficientnet import DentalEfficientNet

@pytest.fixture
def unet(): return DentalUNet(num_classes=15,pretrained=False)

@pytest.fixture
def effnet(): return DentalEfficientNet(num_classes=15,pretrained=False)

def test_unet_output_shape(unet):
    out=unet(torch.randn(2,3,512,512))
    assert out["logits"].shape==(2,15,512,512)
    assert out["aux"].shape==(2,15,512,512)

def test_unet_predict(unet):
    p=unet.predict(torch.randn(1,3,512,512))
    assert p.shape==(1,15,512,512) and 0<=p.min() and p.max()<=1

def test_effnet_output_shape(effnet):
    assert effnet(torch.randn(2,3,512,512)).shape==(2,15)

def test_effnet_predict_proba(effnet):
    p=effnet.predict_proba(torch.randn(1,3,512,512))
    assert p.shape==(1,15) and 0<=p.min() and p.max()<=1
