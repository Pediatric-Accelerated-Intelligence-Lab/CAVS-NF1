import numpy as np
from io_utils import get_img_mask

def calculate_volumes(mydict):
    img, img_obj, mask = get_img_mask(mydict["raw_t1"], mydict["post_proc_seg"])
    mydict.update({"img": img.astype(np.uint8), "mask": mask.astype(np.uint8)})

    multiplier_ml = 0.001 * np.prod(img_obj.GetSpacing())
    unique, frequency = np.unique(mask, return_counts=True)
        
    mydict.update({f"vol_lbl{int(lbl)}": multiplier_ml * count for lbl, count in zip(unique, frequency)})
    mydict["vol_total"] = sum(mydict[f"vol_lbl{int(lbl)}"] for lbl in unique if lbl != 0)

    return mydict

def compare_volumes(volumes_base, volumes_2):
    """Compares the volumes from two time points."""
    volume_changes = {}
    for key in volumes_base:
        if 'vol' in key:
            volume_changes[key] = ((volumes_2.get(key, 0) - volumes_base.get(key, 0))/volumes_base.get(key, 0))*100
    return volume_changes
