PATHOLOGY_CLASSES = {
    0:"caries_enamel",1:"caries_dentin",2:"caries_pulp",
    3:"periodontal_mild",4:"periodontal_moderate",5:"periodontal_severe",
    6:"bone_loss",7:"impacted_wisdom",8:"missing_tooth",9:"tooth_present",
    10:"orthodontic_crowding",11:"orthodontic_spacing",12:"root_canal_treated",
    13:"crown_present",14:"implant",
}
CLASS_NAMES = list(PATHOLOGY_CLASSES.values())
SEVERITY_THRESHOLDS = {
    "caries":      {"mild":0.30,"moderate":0.60,"severe":0.85},
    "periodontal": {"mild":0.25,"moderate":0.50,"severe":0.75},
    "bone_loss_mm":{"mild":2.0, "moderate":4.0, "severe":6.0},
}
PIXEL_MM_RATIO = {"panoramic":0.10,"periapical":0.05,"bitewing":0.05}
FDI_UPPER = [18,17,16,15,14,13,12,11,21,22,23,24,25,26,27,28]
FDI_LOWER = [48,47,46,45,44,43,42,41,31,32,33,34,35,36,37,38]
