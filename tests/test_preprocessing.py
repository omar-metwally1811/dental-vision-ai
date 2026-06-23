import numpy as np, torch, pytest
from src.data.preprocessing import DentalImagePreprocessor

@pytest.fixture
def prep(): return DentalImagePreprocessor(target_size=(512,512))

def test_denoise(prep):
    img=(np.random.rand(256,256)*255).astype(np.uint8)
    assert prep.denoise(img).shape==img.shape

def test_resize_with_padding(prep):
    img=(np.random.rand(300,500)*255).astype(np.uint8)
    assert prep.resize_with_padding(img,(512,512)).shape==(512,512)

def test_to_3channel(prep):
    img=(np.random.rand(512,512)*255).astype(np.uint8)
    r=prep.to_3channel(img)
    assert r.shape==(512,512,3)
    np.testing.assert_array_equal(r[:,:,0],r[:,:,1])

def test_normalize_tensor(prep):
    img=(np.random.rand(512,512,3)*255).astype(np.uint8)
    t=prep.normalize_tensor(img)
    assert isinstance(t,torch.Tensor) and t.shape==(3,512,512) and t.dtype==torch.float32
