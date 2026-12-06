import os, re, glob
import h5py
import numpy as np
from sklearn.model_selection import train_test_split
from .config import DATA_DIR, SPLIT_SEED

def list_patient_files(data_dir=DATA_DIR):
    """Return sorted file list and {patient_id: [(slice_idx, path), ...]} in v1 key order."""
    files = sorted(glob.glob(os.path.join(data_dir, "*.h5")))
    p2f = {}
    for fp in files:
        m = re.match(r"volume_(\d+)_slice_(\d+)\.h5", os.path.basename(fp))
        if m:
            p2f.setdefault(int(m.group(1)), []).append((int(m.group(2)), fp))
    for p in p2f:
        p2f[p].sort()
    return files, p2f

def original_split(p2f):
    """Exact replica of the v1 split (key order = sorted file order, seed 42)."""
    unique = list(p2f.keys())
    train_val, test = train_test_split(unique, test_size=0.20, random_state=SPLIT_SEED)
    train, val = train_test_split(train_val, test_size=0.125, random_state=SPLIT_SEED)
    return train, val, test

def read_slice(fp):
    with h5py.File(fp, "r") as f:
        img = np.asarray(f["image"], dtype=np.float32).transpose(2, 0, 1)  # (4,H,W)
        msk = np.asarray(f["mask"], dtype=np.uint8).transpose(2, 0, 1)     # (3,H,W)
    return img, msk

def load_volume(pid, p2f):
    """Image (4,H,W,Z) float32, raw 3-channel mask (3,H,W,Z) uint8, slice indices."""
    imgs, msks, idx = [], [], []
    for z, fp in p2f[pid]:
        i, m = read_slice(fp)
        imgs.append(i); msks.append(m); idx.append(z)
    return np.stack(imgs, -1), np.stack(msks, -1), idx

def to_regions(msk3, chmap):
    """Raw mask channels -> (3,...) region targets [WT, TC, ET].
    chmap = {'NCR': c, 'ED': c, 'ET': c}, set after Gate G0."""
    ncr, ed, et = (msk3[chmap[k]] > 0 for k in ("NCR", "ED", "ET"))
    return np.stack([ncr | ed | et, ncr | et, et]).astype(np.uint8)
