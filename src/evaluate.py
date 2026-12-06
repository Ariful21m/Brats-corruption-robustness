"""v2.1 evaluation engine: brain-restricted corruptions (K.RESTRICT_TO_BRAIN).
One row per (patient, condition, arch, seed|ens, threshold convention, engine).
engine = "brain"        primary result: corruption inside the skull-stripped brain only
engine = "unrestricted" diagnostic: the v2.0 engine (all voxels) for Noise/Bias/Gamma at severity 3, core models, to locate false positives
python -m src.evaluate --mode v2 --gpu 0 --part 0 --nparts 2 --out outputs/eval_v21   (v1 = original Phase-1 checkpoints)"""
import os, glob, time, argparse, multiprocessing as mp
import numpy as np, pandas as pd, torch
from concurrent.futures import ProcessPoolExecutor
from monai.metrics import compute_hausdorff_distance, compute_average_surface_distance
from . import config as C, data as D, models as M, corruptions as K

CORE = ["unet", "attunet", "resunet", "darunet", "swinunetr"]
ABL = ["darunet_noaspp", "darunet_nocbam"]
S3 = [("Clean", 0)] + [(s, 3) for s in K.SHIFTS]
DIAG = [(s, 3) for s in ("Noise", "Bias", "Gamma")]   # the three corruptions with the largest non-brain false positives in Run A
LOGIT05 = float(1 / (1 + np.exp(-0.5)))            # v1 convention: logit > 0.5  <=>  prob > 0.6225
INPUT_ROOT = os.environ.get("BTS_INPUT", "/kaggle/input")

def surface(pred_bits, gt_bits, shape):              # WT HD95 / ASSD (voxels = mm), MONAI as in v1
    n = int(np.prod(shape))
    pred = np.unpackbits(pred_bits)[:n].reshape(shape).astype(bool)
    gt = np.unpackbits(gt_bits)[:n].reshape(shape).astype(bool)
    if pred.sum() == 0: return float("nan"), float("nan")
    p, g = torch.from_numpy(pred)[None, None], torch.from_numpy(gt)[None, None]
    return (compute_hausdorff_distance(p, g, include_background=True, percentile=95).item(),
            compute_average_surface_distance(p, g, include_background=True, symmetric=True).item())

def find_runs():
    runs = {}
    pats = [f"{C.WORK}/runs/*_s[0-9]/best.pth", f"{INPUT_ROOT}/**/runs/*_s[0-9]/best.pth"]
    for f in [x for p in pats for x in sorted(glob.glob(p, recursive=True))]:
        d = os.path.dirname(f)
        if os.path.exists(f"{d}/done.json"): runs.setdefault(os.path.basename(d), f)
    return runs

def load_models(mode, dev):
    out = {}
    if mode == "v2":
        runs = find_runs()
        for a in CORE + ABL:
            for s in (0, 1, 2):
                n = f"{a}_s{s}"
                if n not in runs: print("MISSING RUN", n, flush=True); continue
                m = M.build(a, 3); m.load_state_dict(torch.load(runs[n], map_location="cpu", weights_only=True))
                out[(a, str(s))] = m.to(dev).eval()
    else:
        for a, path in C.ORIG_CKPT.items():
            hits = glob.glob(f"{INPUT_ROOT}/**/{os.path.basename(path)}", recursive=True)
            out[(a, "v1")] = M.load_v1(a, hits[0] if hits else path).to(dev).eval()
    print("models loaded:", sorted(out), flush=True)
    return out

@torch.no_grad()
def probs(model, x, dev):                            # x (Z,4,H,W) cpu -> (C,H,W,Z) fp32 probabilities on dev
    out = []
    for z0 in range(0, x.shape[0], 32):
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            lg = model(x[z0:z0 + 32].to(dev, non_blocking=True))
        out.append(torch.sigmoid(lg.float()))
    return torch.cat(out).permute(1, 2, 3, 0)

def calib(p, y, bm, nb=10):
    out = {}
    for tag, rel in (("fg", y | (p > 0.01)), ("brain", bm)):
        pr, yr = p[rel], y[rel].float(); n = pr.numel()
        keys = [f"ece_{tag}"] + (["n_fg", "brier_fg", "entropy_fg"] + [f"bin{b}_{k}" for b in range(nb) for k in "npy"] if tag == "fg" else [])
        if n < 50:
            out.update({k: float("nan") for k in keys}); continue
        idx = torch.clamp((pr * nb).long(), max=nb - 1)
        cnt = torch.bincount(idx, minlength=nb).float()
        sp = torch.bincount(idx, weights=pr, minlength=nb); sy = torch.bincount(idx, weights=yr, minlength=nb)
        out[f"ece_{tag}"] = ((sp - sy).abs().sum() / n).item()
        if tag == "fg":
            e = 1e-7
            out.update(n_fg=n, brier_fg=((pr - yr) ** 2).mean().item(),
                       entropy_fg=(-(pr * torch.log(pr + e) + (1 - pr) * torch.log(1 - pr + e))).mean().item())
            for b in range(nb):
                out[f"bin{b}_n"], out[f"bin{b}_p"], out[f"bin{b}_y"] = cnt[b].item(), sp[b].item(), sy[b].item()
    return out

def row_metrics(p, pb, gt, tf, bm):
    w, g = pb[0], gt[0]
    tp = (w & g).sum().item(); fp = (w & ~g).sum().item(); fn = (~w & g).sum().item(); tn = w.numel() - tp - fp - fn
    r = dict(tp=tp, fp=fp, fn=fn, tn=tn,
             dice_wt=2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 1.0,
             iou_wt=tp / (tp + fp + fn) if (tp + fp + fn) else 1.0,
             sens_wt=tp / (tp + fn) if (tp + fn) else float("nan"),
             spec_wt=tn / (tn + fp), prec_wt=tp / (tp + fp) if (tp + fp) else float("nan"),
             acc_wt=(tp + tn) / w.numel(),
             volerr_wt=abs((tp + fp) - (tp + fn)) / (tp + fn) if (tp + fn) else float("nan"),
             fp_tumourfree_wt=w[:, :, tf].sum().item(),
             fp_outbrain_wt=(w & ~bm).sum().item(),                       # false positives outside the brain mask
             fp_tf_inbrain_wt=(w[:, :, tf] & bm[:, :, tf]).sum().item())  # ... on tumour-free slices, inside the brain
    for c, nm in ((1, "tc"), (2, "et")):
        if p.shape[0] == 3:
            den = pb[c].sum().item() + gt[c].sum().item()
            r[f"dice_{nm}"] = 2 * (pb[c] & gt[c]).sum().item() / den if den else 1.0
        else:
            r[f"dice_{nm}"] = float("nan")
    r.update(calib(p[0], g, bm))
    return r

def append(df, path):
    if os.path.exists(path):
        df.reindex(columns=pd.read_csv(path, nrows=0).columns).to_csv(path, mode="a", header=False, index=False)
    else:
        df.to_csv(path, index=False)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["v2", "v1"], default="v2"); ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--part", type=int, default=0); ap.add_argument("--nparts", type=int, default=1)
    ap.add_argument("--out", default=f"{C.OUT}/eval_v21")
    a = ap.parse_args()
    assert K.RESTRICT_TO_BRAIN, "v2.1 evaluation expects the brain-restricted engine"
    pool = ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context("spawn"))   # before CUDA init
    dev = torch.device(f"cuda:{a.gpu}" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda": torch.cuda.set_device(dev)
    os.makedirs(a.out, exist_ok=True)
    csv = f"{a.out}/rows_{a.mode}_part{a.part}.csv"
    files, p2f = D.list_patient_files(); tr, va, te = D.original_split(p2f)
    pats = te[a.part::a.nparts]
    done = set(pd.read_csv(csv, usecols=["patient"]).patient.unique()) if os.path.exists(csv) else set()
    models = load_models(a.mode, dev)
    archs = list(dict.fromkeys(k[0] for k in models))
    for pid in pats:
        if pid in done: continue
        t0 = time.time()
        vol_np, msk, _ = D.load_volume(pid, p2f); vol = torch.from_numpy(vol_np)
        gt = torch.from_numpy(D.to_regions(msk, C.CHMAP).astype(bool)).to(dev)
        tf = gt[0].sum(dim=(0, 1)) == 0
        bm_c = K.slice_brain_mask(vol); bm = bm_c.to(dev); gtw_np = gt[0].cpu().numpy()
        gt_bits, shape = np.packbits(gtw_np), gtw_np.shape
        conds = [(s, v, True) for s, v in K.CONDITIONS if not (a.mode == "v1" and (s, v) not in S3)]
        if a.mode == "v2":
            conds += [(s, v, False) for s, v in DIAG]
        rows, futs = [], []
        for shift, sev, restricted in conds:
            cv = K.apply_shift(vol, shift, sev, pid, restrict=restricted)
            engine = "brain" if restricted else "unrestricted"
            q = (dict(rpsnr=float("nan"), nrmse=float("nan")) if shift == "Clean"
                 else dict(rpsnr=K.robust_psnr(vol, cv, bm_c), nrmse=K.nrmse(vol, cv, bm_c)))
            x = cv.permute(3, 0, 1, 2).contiguous()
            for arch in archs:
                if arch in ABL and ((shift, sev) not in S3 or not restricted): continue
                ps = []
                for (ar, tag), m in models.items():
                    if ar != arch: continue
                    p = probs(m, x, dev); ps.append(p)
                    convs = [("p0.5", 0.5)] + ([("logit0.5", LOGIT05)] if a.mode == "v1" and arch in ("attunet", "resunet") else [])
                    for conv, thr in convs:
                        pb = p > thr
                        r = dict(patient=pid, shift=shift, sev=sev, arch=arch, seed=tag, conv=conv, engine=engine, **q)
                        r.update(row_metrics(p, pb, gt, tf, bm)); rows.append(r)
                        if restricted and (shift, sev) in S3:      # HD95/ASSD: clean and severity 3 only
                            futs.append((len(rows) - 1, pool.submit(surface, np.packbits(pb[0].cpu().numpy()), gt_bits, shape)))
                if a.mode == "v2" and restricted and len(ps) >= 2:
                    P = torch.stack(ps); pm = P.mean(0); pb = pm > 0.5
                    r = dict(patient=pid, shift=shift, sev=sev, arch=arch, seed="ens", conv="p0.5", engine=engine, **q)
                    r.update(row_metrics(pm, pb, gt, tf, bm))
                    rel = gt[0] | (pm[0] > 0.01)
                    r["var_fg"] = P[:, 0].var(0, unbiased=False)[rel].mean().item(); r["n_members"] = len(ps)
                    rows.append(r)
                del ps
        for i, f in futs:
            rows[i]["hd95_wt"], rows[i]["assd_wt"] = f.result()
        append(pd.DataFrame(rows), csv)
        print(f"[{a.mode} part{a.part}] patient {pid} done in {(time.time() - t0) / 60:.1f} min", flush=True)
    print("ALL DONE", csv, flush=True)

if __name__ == "__main__":
    main()
