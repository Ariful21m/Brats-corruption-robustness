"""Corruption engine v2.1 (used for all final results). Changes vs v1:
- SHA-256 seeds (identical across sessions and processes)
- Noise / Bias: TorchIO, applied after subtracting the per-channel volume minimum
- Gamma: fixed strength |log gamma| = 0.2/0.4/0.6 with random direction; per-channel clipping at the 0.5-99.5th percentiles
- Motion: own k-space simulation; in-plane rotation of exactly 2/5/10 deg (random direction), no translation,
  occurring at 55% of a sequential Cartesian acquisition; k-space centre from the original image (no anatomy shift)
- Resolution: in-plane bilinear down/up-sampling, factors 1.5/2.5/4.0
- Combined: Noise -> Motion -> Bias -> Gamma -> Resolution, same severity
- v2.1: after corruption, every voxel outside the skull-stripped brain keeps its clean value (as skull stripping
  after acquisition would do); v2.0 = the same engine without this step (restrict=False)"""
import hashlib
import numpy as np
import torch, torch.nn.functional as F
import torchio as tio

DATA_SD = 0.939
PARAMS = {"Noise": {1: 0.05 * DATA_SD, 2: 0.15 * DATA_SD, 3: 0.30 * DATA_SD},
          "Motion": {1: 2.0, 2: 5.0, 3: 10.0},          # degrees (exact), no translation
          "Bias": {1: 0.10, 2: 0.25, 3: 0.40},
          "Gamma": {1: 0.2, 2: 0.4, 3: 0.6},              # |log gamma|
          "Resolution": {1: 1.5, 2: 2.5, 3: 4.0}}
MOTION_SHIFT_VOX, MOTION_TIME = 0.0, 0.55
SHIFTS = ["Noise", "Motion", "Bias", "Gamma", "Resolution", "Combined"]
CONDITIONS = [("Clean", 0)] + [(s, v) for s in SHIFTS for v in (1, 2, 3)]
COMBINED_ORDER = ["Noise", "Motion", "Bias", "Gamma", "Resolution"]

def seed_for(pid, shift, sev):
    return int(hashlib.sha256(f"{pid}|{shift}|{sev}".encode()).hexdigest()[:8], 16)

def background(vol):
    return vol.amin(dim=(1, 2, 3), keepdim=True)

def _tio(vol, transform):
    bg = background(vol)
    subj = tio.Subject(image=tio.ScalarImage(tensor=(vol - bg).contiguous()))
    return transform(subj)["image"].data.float() + bg

def fixed_gamma(vol, g, rng, pct=(0.5, 99.5)):
    gamma = float(np.exp(g if rng.random() < 0.5 else -g))
    out = torch.empty_like(vol)
    for c in range(vol.shape[0]):
        lo, hi = (float(x) for x in np.percentile(vol[c].numpy(), pct))
        out[c] = torch.clamp((torch.clamp(vol[c], lo, hi) - lo) / (hi - lo + 1e-8), 0, 1) ** gamma * (hi - lo) + lo
    return out

def motion_inplane(vol, deg, rng, shift=MOTION_SHIFT_VOX, t=MOTION_TIME):
    C, H, W, Z = vol.shape
    bg = background(vol)
    x = (vol - bg).permute(3, 0, 1, 2).reshape(Z * C, 1, H, W)
    th = np.deg2rad(deg * rng.choice([-1.0, 1.0]))
    dx, dy = shift * rng.choice([-1.0, 1.0]), shift * rng.choice([-1.0, 1.0])
    A = torch.tensor([[np.cos(th), -np.sin(th), 2 * dx / W],
                      [np.sin(th),  np.cos(th), 2 * dy / H]], dtype=torch.float32)
    grid = F.affine_grid(A.unsqueeze(0).repeat(x.shape[0], 1, 1), list(x.shape), align_corners=False)
    moved = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    k0 = torch.fft.fftshift(torch.fft.fft2(x), dim=(-2, -1))
    k1 = torch.fft.fftshift(torch.fft.fft2(moved), dim=(-2, -1))
    r = int(round(t * H))                      # rows acquired after the movement (centre row H//2 < r)
    k0[..., r:, :] = k1[..., r:, :]
    out = torch.fft.ifft2(torch.fft.ifftshift(k0, dim=(-2, -1))).abs()
    return out.reshape(Z, C, H, W).permute(1, 2, 3, 0).contiguous() + bg

def low_resolution(vol, factor):
    x = vol.permute(3, 0, 1, 2); H, W = x.shape[-2:]
    low = F.interpolate(x, scale_factor=1 / factor, mode="bilinear", align_corners=False)
    return F.interpolate(low, size=(H, W), mode="bilinear", align_corners=False).permute(1, 2, 3, 0).contiguous()

def _shift(vol, shift, sev, pid):                 # v2.0 engine, unchanged (acts on every voxel)
    """vol: torch float32 (4,H,W,Z) CPU. Deterministic for (pid, shift, sev)."""
    if shift == "Clean" or sev == 0:
        return vol.clone()
    if shift == "Combined":
        out = vol.clone()
        for st in COMBINED_ORDER:
            out = _shift(out, st, sev, pid)
        return out
    seed = seed_for(pid, shift, sev)
    torch.manual_seed(seed); np.random.seed(seed % (2**32 - 1)); rng = np.random.default_rng(seed)
    if shift == "Resolution": return low_resolution(vol, PARAMS["Resolution"][sev])
    if shift == "Gamma":      return fixed_gamma(vol, PARAMS["Gamma"][sev], rng)
    if shift == "Motion":     return motion_inplane(vol, PARAMS["Motion"][sev], rng)
    if shift == "Noise":
        s = PARAMS["Noise"][sev]; return _tio(vol, tio.RandomNoise(std=(s, s)))
    if shift == "Bias":
        return _tio(vol, tio.RandomBiasField(coefficients=PARAMS["Bias"][sev], order=3))
    raise ValueError(shift)

# ---- v2.1: corruptions restricted to the skull-stripped brain -------------------------------------
# The h5 background differs between slices (empty slices are 0, brain slices have their own background
# value), so the v2.0 engine also changed non-brain voxels and the networks then predicted tumour on them.
# A real pipeline skull-strips after acquisition, so v2.1 keeps every voxel outside the brain at its clean value.
RESTRICT_TO_BRAIN = True

def slice_brain_mask(vol, tol=1e-4):
    """(C,H,W,Z) -> (H,W,Z) bool: voxel differs from its own slice background (per-channel, per-slice minimum)."""
    return ((vol - vol.amin(dim=(1, 2), keepdim=True)).abs() > tol).any(0)

def apply_shift(vol, shift, sev, pid, restrict=None):
    out = _shift(vol, shift, sev, pid)
    if (RESTRICT_TO_BRAIN if restrict is None else restrict) and not (shift == "Clean" or sev == 0):
        out = torch.where(slice_brain_mask(vol).unsqueeze(0), out, vol)
    return out

# ---------- image-quality measures ----------
def brain_mask(vol, tol=1e-3):
    return (vol - background(vol)).abs().sum(0) > tol

def robust_psnr(clean, corr, bm):
    lo, hi = np.percentile(clean[:, bm].numpy(), (0.5, 99.5))
    mse = float(((clean - corr)[:, bm] ** 2).mean())
    return float("inf") if mse == 0 else 10 * np.log10((hi - lo) ** 2 / mse)

def nrmse(clean, corr, bm):
    return float(((clean - corr)[:, bm] ** 2).mean().sqrt() / clean[:, bm].std())

def com_shift(clean, corr):
    def com(v):
        x = (v[0] - v[0].min()).clamp(min=0).numpy(); g = np.indices(x.shape)
        return np.array([(gi * x).sum() / x.sum() for gi in g])
    return float(np.linalg.norm(com(corr) - com(clean)))
