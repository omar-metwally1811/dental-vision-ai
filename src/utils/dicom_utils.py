import numpy as np
try:
    import pydicom; PYDICOM=True
except ImportError:
    PYDICOM=False

def load_dicom(path):
    if not PYDICOM: raise ImportError("pip install pydicom")
    ds = pydicom.dcmread(str(path))
    img = ds.pixel_array.astype(np.float32)
    meta = {k: getattr(ds, k, None) for k in
            ["PatientID","StudyDate","Modality","Manufacturer","Rows","Columns"]}
    return img, meta
