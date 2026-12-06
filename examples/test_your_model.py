"""
Evaluate a slice-wise brain-tumor segmentation model in Scenario A (brain only) and Scenario B (whole image).

Usage (from the repository root):
    python examples/test_your_model.py <folder with BraTS 2020 h5 slices> <checkpoint.pth> <architecture> [n_patients]

<architecture> is one of: unet, attunet, resunet, darunet, darunet_noaspp, darunet_nocbam, swinunetr
(the 21 retrained checkpoints are on Zenodo). To test YOUR model, replace `load_model` with your own loader;
it must map a batch (N, 4, H, W) of z-scored FLAIR/T1/T1ce/T2 slices to logits whose channel 0 is whole tumor.
"""
import sys
import numpy as np
import torch

sys.path.insert(0, ".")
from src import corruptions as K          # noqa: E402
from src import data as D                 # noqa: E402
from src import models as M               # noqa: E402

CHMAP = {"NCR": 0, "ED": 1, "ET": 2}       # BraTS 2020 h5 mask channels


def load_model(path, arch, device):
    model = M.build(arch, 3)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.to(device).eval()


@torch.no_grad()
def predict_wt(model, vol, device, batch=32):
    """vol (4, H, W, Z) -> boolean whole-tumor mask (H, W, Z); every slice is predicted, as in the paper."""
    x = vol.permute(3, 0, 1, 2).contiguous()
    out = []
    for i in range(0, x.shape[0], batch):
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(x[i:i + batch].to(device))
        out.append((torch.sigmoid(logits.float())[:, 0] > 0.5).cpu())
    return torch.cat(out).permute(1, 2, 0).numpy()


def dice(pred, gt):
    s = pred.sum() + gt.sum()
    return 1.0 if s == 0 else 2.0 * (pred & gt).sum() / s


def main():
    data_dir, ckpt, arch = sys.argv[1], sys.argv[2], sys.argv[3]
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 5
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(ckpt, arch, device)
    _, p2f = D.list_patient_files(data_dir)
    _, _, test = D.original_split(p2f)                          # the 74 test patients of the paper
    rows = []
    for pid in test[:n]:
        img, msk, _ = D.load_volume(pid, p2f)
        vol = torch.from_numpy(img)
        gt = D.to_regions(msk, CHMAP)[0].astype(bool)
        clean = dice(predict_wt(model, vol, device), gt)
        for shift in K.SHIFTS:
            for scen, restrict in (("A", True), ("B", False)):
                v = K.apply_shift(vol, shift, 3, pid, restrict=restrict)
                rows.append((pid, shift, scen, clean, dice(predict_wt(model, v, device), gt)))
        print(f"patient {pid}: clean Dice {clean:.3f}")
    print("\ncorruption  scenario  mean Dice drop (clean - S3)")
    for shift in K.SHIFTS:
        for scen in ("A", "B"):
            d = [c - s for p, sh, sc, c, s in rows if sh == shift and sc == scen]
            print(f"{shift:<11} {scen:<9} {np.mean(d):+.3f}")


if __name__ == "__main__":
    main()
