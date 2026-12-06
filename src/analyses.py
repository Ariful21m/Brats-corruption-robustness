"""Run B (v2.1, brain-restricted corruptions): mechanism and trust analyses (NB05 runs the main stage only).

Stages (run as `python -m src.analyses --stage ...`):
  prep     temperature fit on clean validation + CBAM mean gates (GPU)
  timing   forward-only timing, FLOPs, peak memory (GPU, idle card)
  quality  PSNR / NRMSE / centre-of-mass shift of all 74 x 18 corrupted volumes (CPU)
  main     per test patient: frozen ablation, MC dropout, temperature scaling + CCA,
           Grad-CAM / Layer-CAM, qualitative slices (GPU; --part/--nparts split)
Every output row is per patient; all files are resumable.
"""
import os, sys, glob, json, time, types, argparse, hashlib
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from scipy import ndimage, optimize
from scipy.special import expit
from .config import CHMAP, OUT, WORK
from .data import list_patient_files, original_split, load_volume, read_slice, to_regions
from . import models as M
from . import corruptions as K

AOUT = f"{OUT}/analyses_v21"
CORE = ["unet", "attunet", "resunet", "darunet", "swinunetr"]
S3 = [("Clean", 0)] + [(s, 3) for s in K.SHIFTS]               # clean + six severity-3
MC_CONDS = [("Clean", 0), ("Noise", 3), ("Bias", 3)]
SEL = [(a, 0) for a in CORE] + [("darunet", 1), ("darunet", 2)]  # T-scaling, CCA, CAM
VARIANTS = ["intact", "cbam_mean", "aspp_local", "both"]
N_MC, N_GATE, GATE_SEED, BS = 20, 200, 42, 32
MIN_BRAIN, CCA_MIN, N_CAM_SAVE, NB = 576, 100, 10, 10
STRUCT = np.ones((3, 3, 3), bool)


def hseed(*parts):
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- models
def find_runs():
    runs = {}
    pats = [f"{WORK}/runs/*_s[0-9]/best.pth", f"{os.environ.get('BTS_INPUT', '/kaggle/input')}/**/runs/*_s[0-9]/best.pth"]
    for f in [x for p in pats for x in sorted(glob.glob(p, recursive=True))]:
        d = os.path.dirname(f)
        if os.path.exists(f"{d}/done.json"):
            runs.setdefault(os.path.basename(d), f)
    return runs


def load_model(arch, seed, runs, dev):
    key = f"{arch}_s{seed}"
    if key not in runs:
        raise FileNotFoundError(f"MISSING RUN {key}")
    try:
        sd = torch.load(runs[key], map_location="cpu", weights_only=True)
    except Exception:
        sd = torch.load(runs[key], map_location="cpu", weights_only=False)
    for k in ("model", "state_dict", "model_state", "net"):
        if isinstance(sd, dict) and isinstance(sd.get(k), dict):
            sd = sd[k]
            break
    sd = {k.replace("module.", "", 1).replace("_orig_mod.", "", 1): v for k, v in sd.items()}
    m = M.build(arch, out_channels=3)
    m.load_state_dict(sd, strict=True)
    return m.to(dev).eval()


@torch.no_grad()
def logits_wt(model, vol, dev, bs=BS):
    """vol (C,H,W,Z) -> whole-tumour logits (Z,H,W) float32 on dev; AMP as in the main evaluation."""
    C, H, W, Z = vol.shape
    out = torch.empty((Z, H, W), dtype=torch.float32, device=dev)
    for z0 in range(0, Z, bs):
        x = vol[..., z0:z0 + bs].permute(3, 0, 1, 2).to(dev, non_blocking=True)
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            y = model(x)
        if isinstance(y, (list, tuple)):
            y = y[0]
        out[z0:z0 + x.shape[0]] = y[:, 0].float()
    return out


def probs_np(model, vol, dev):
    return torch.sigmoid(logits_wt(model, vol, dev)).cpu().numpy()


# ---------------------------------------------------------------- metrics
def overlap(pred, gt, tf):
    tp = int(np.count_nonzero(pred & gt)); fp = int(np.count_nonzero(pred & ~gt)); fn = int(np.count_nonzero(~pred & gt))
    den = 2 * tp + fp + fn
    return dict(dice=2 * tp / den if den else 1.0,
                sens=tp / (tp + fn) if tp + fn else np.nan,
                prec=tp / (tp + fp) if tp + fp else np.nan,
                fp=fp, fp_tf=int(np.count_nonzero(pred[tf])), vol_pred=tp + fp, vol_gt=tp + fn)


def _ece(pp, yy):
    n = pp.size
    idx = np.minimum((pp * NB).astype(np.int64), NB - 1)
    cnt = np.bincount(idx, minlength=NB)
    sp = np.bincount(idx, pp, NB); sy = np.bincount(idx, yy, NB)
    nz = cnt > 0
    return float(np.abs(sy[nz] - sp[nz]).sum() / n)


def calib(p, y):
    """Foreground ECE exactly as v1/main: voxels with GT=1 or p>0.01, 10 equal bins, NaN if <50 voxels."""
    rel = y | (p > 0.01)
    pp = p[rel].astype(np.float64); yy = y[rel].astype(np.float64); n = pp.size
    if n < 50:
        return dict(ece_fg=np.nan, n_fg=n, brier_fg=np.nan, nll_fg=np.nan, ent_fg=np.nan)
    pc = np.clip(pp, 1e-7, 1 - 1e-7)
    return dict(ece_fg=_ece(pp, yy), n_fg=n, brier_fg=float(np.mean((pp - yy) ** 2)),
                nll_fg=float(-np.mean(yy * np.log(pc) + (1 - yy) * np.log(1 - pc))),
                ent_fg=float(-np.mean(pc * np.log(pc) + (1 - pc) * np.log(1 - pc))))


def ece_mask(p, y, m):
    return _ece(p[m].astype(np.float64), y[m].astype(np.float64)) if m.sum() >= 50 else np.nan


def cca(pred, gt):
    lab, n = ndimage.label(pred, structure=STRUCT)
    if n == 0:
        return pred, pred, 0, 0
    sizes = np.bincount(lab.ravel(), minlength=n + 1); sizes[0] = 0
    keep = sizes >= CCA_MIN; keep[0] = False
    lcc = np.zeros(n + 1, bool); lcc[int(sizes.argmax())] = True
    touch = np.bincount(lab[gt], minlength=n + 1) > 0; touch[0] = False
    fp_disjoint = int(np.count_nonzero(pred & ~gt & ~touch[lab]))
    return keep[lab], lcc[lab], fp_disjoint, int(n)


def append_csv(path, rows):
    if not rows:
        return
    df = pd.DataFrame(rows)
    if os.path.exists(path):
        cols = list(pd.read_csv(path, nrows=0).columns)
        df = df.reindex(columns=cols + [c for c in df.columns if c not in cols])
        if list(df.columns) != cols:          # new columns: rewrite header once
            old = pd.read_csv(path)
            pd.concat([old, df]).to_csv(path, index=False)
            return
        df.to_csv(path, mode="a", header=False, index=False)
    else:
        df.to_csv(path, index=False)


def load_patient(pid, p2f):
    img, msk, _ = load_volume(pid, p2f)
    vol = torch.from_numpy(img).float()                                  # (C,H,W,Z)
    gt = to_regions(msk, CHMAP)[0].astype(bool).transpose(2, 0, 1)        # (Z,H,W) whole tumour
    bm = K.slice_brain_mask(vol).numpy().transpose(2, 0, 1)               # (Z,H,W) slice-wise brain mask
    return vol, gt, bm


# ---------------------------------------------------------------- ablation (frozen, scale-preserving)
def cbam_modules(model):
    ca = [m for m in model.modules() if type(m).__name__ == "ChannelAttention"]
    sa = [m for m in model.modules() if type(m).__name__ == "SpatialAttention"]
    return ca, sa


def gate_slices(val, p2f):
    si_path = f"{OUT}/slice_index.csv"
    if os.path.exists(si_path):
        si = pd.read_csv(si_path)
        cand = si[si.patient.isin(val) & (si.brain_vox >= MIN_BRAIN)][["patient", "slice"]]
    else:
        rows = []
        for pid in sorted(val):
            for z, fp in p2f[pid]:
                img, _ = read_slice(fp)
                bg = img.reshape(4, -1).min(1)[:, None, None]
                if (np.abs(img - bg).sum(0) > 1e-3).sum() >= MIN_BRAIN:
                    rows.append((pid, z))
        cand = pd.DataFrame(rows, columns=["patient", "slice"])
    pick = cand.sort_values(["patient", "slice"]).sample(min(N_GATE, len(cand)), random_state=GATE_SEED)
    return [(int(p), int(z)) for p, z in zip(pick.patient, pick.slice)]


@torch.no_grad()
def compute_gates(model, slices, p2f, dev):
    ca, sa = cbam_modules(model)
    acc_ca, acc_sa, hs, n = [None] * len(ca), [0.0] * len(sa), [], [0]
    def mk_ca(i):
        def h(m, inp, out):
            s = out.float().sum(0, keepdim=True)
            acc_ca[i] = s if acc_ca[i] is None else acc_ca[i] + s
        return h
    def mk_sa(i):
        def h(m, inp, out):
            acc_sa[i] += float(out.float().mean(dim=(1, 2, 3)).sum())
        return h
    hs += [m.register_forward_hook(mk_ca(i)) for i, m in enumerate(ca)]
    hs += [m.register_forward_hook(mk_sa(i)) for i, m in enumerate(sa)]
    fmap = {pid: dict(p2f[pid]) for pid in {p for p, _ in slices}}
    try:
        for b in range(0, len(slices), BS):
            x = torch.stack([torch.from_numpy(read_slice(fmap[p][z])[0]) for p, z in slices[b:b + BS]]).to(dev)
            model(x); n[0] += x.shape[0]
    finally:
        for h in hs: h.remove()
    return {"ca": [a.cpu() / n[0] for a in acc_ca], "sa": [s / n[0] for s in acc_sa], "n": n[0]}


def aspp_local_forward(self, x):
    loc = self.aspp_layers[0](x)                                   # the local 1x1 branch
    return self.project(torch.cat([loc] * (len(self.aspp_layers) + 1), dim=1))


class _Restore:
    def __init__(self, m): self.m = m
    def remove(self):
        if "forward" in self.m.__dict__: del self.m.forward


def apply_variant(model, variant, gates, dev):
    hs = []
    if variant in ("cbam_mean", "both"):
        ca, sa = cbam_modules(model)
        assert len(ca) == len(gates["ca"]) == 4 and len(sa) == len(gates["sa"]) == 4, "expected 4 CBAM blocks"
        for m, g in zip(ca, gates["ca"]):
            g = g.to(dev)
            hs.append(m.register_forward_hook(lambda mod, i, o, g=g: g.to(o.dtype).expand_as(o).contiguous()))
        for m, g in zip(sa, gates["sa"]):
            hs.append(m.register_forward_hook(lambda mod, i, o, g=g: torch.full_like(o, g)))
    if variant in ("aspp_local", "both"):
        aspp = [m for m in model.modules() if type(m).__name__ == "ASPP"]
        assert len(aspp) == 1, "expected one ASPP"
        aspp[0].forward = types.MethodType(aspp_local_forward, aspp[0])
        hs.append(_Restore(aspp[0]))
    return hs


# ---------------------------------------------------------------- MC dropout
def set_mc(model, on):
    model.eval()
    n = 0
    for m in model.modules():
        if isinstance(m, (torch.nn.Dropout, torch.nn.Dropout2d, torch.nn.Dropout3d)):
            m.train(on); n += 1
    return n


def bin_ent(p):
    p = p.clamp(1e-7, 1 - 1e-7)
    return -(p * p.log() + (1 - p) * (1 - p).log())


# ---------------------------------------------------------------- CAM
def cam_layers(m, a):
    if a == "unet": return {"bottleneck": m.bottleneck, "skipfusion": m.ups[1]}
    if a in ("attunet", "resunet"): return {"bottleneck": m.bottleneck, "skipfusion": m.dec4}
    if a.startswith("darunet"): return {"bottleneck": m.bottleneck, "skipfusion": m.decoder_blocks[0]}
    core = next(mm for mm in m.modules() if hasattr(mm, "encoder10") and hasattr(mm, "decoder5"))
    return {"bottleneck": core.encoder10, "skipfusion": core.decoder5}


def cam_maps(model, layers, x, g):
    """One forward/backward; Grad-CAM and Layer-CAM for every hooked layer, at input resolution (ReLU'd, raw)."""
    acts, grads, hs, pinfo = {}, {}, [], {}
    H, W = x.shape[-2:]
    for ln, mod in layers.items():
        def fh(mod, inp, out, ln=ln):
            o = out[0] if isinstance(out, (tuple, list)) else out
            acts[ln] = o
            o.register_hook(lambda gr, ln=ln: grads.__setitem__(ln, gr))
        hs.append(mod.register_forward_hook(fh))
    vit = next((mm.swinViT for mm in model.modules() if hasattr(mm, "swinViT")), None)
    if vit is not None:
        def pre(mod, args):
            xp = args[0]; Hp, Wp = xp.shape[-2:]
            for oy in sorted({0, (Hp - H) // 2, Hp - H}):
                for ox in sorted({0, (Wp - W) // 2, Wp - W}):
                    if torch.allclose(xp[..., oy:oy + H, ox:ox + W].float(), x.float(), atol=1e-4):
                        pinfo.update(size=(Hp, Wp), oy=oy, ox=ox, guessed=False); return
            pinfo.update(size=(Hp, Wp), oy=(Hp - H) // 2, ox=(Wp - W) // 2, guessed=True)
        hs.append(vit.register_forward_pre_hook(pre))
    try:
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            y = model(x)
            if isinstance(y, (list, tuple)): y = y[0]
            (torch.sigmoid(y[0, 0].float()) * g).sum().backward()
    finally:
        for h in hs: h.remove()
    out = {}
    for ln in layers:
        A = acts[ln].detach().float(); G = grads[ln].float()
        gc = F.relu((G.mean(dim=(2, 3), keepdim=True) * A).sum(1, keepdim=True))
        lc = F.relu((F.relu(G) * A).sum(1, keepdim=True))
        res = []
        for c in (gc, lc):
            if pinfo:
                c = F.interpolate(c, size=pinfo["size"], mode="bilinear", align_corners=False)
                c = c[..., pinfo["oy"]:pinfo["oy"] + H, pinfo["ox"]:pinfo["ox"] + W]
            else:
                c = F.interpolate(c, size=(H, W), mode="bilinear", align_corners=False)
            res.append(c[0, 0].cpu().numpy().astype(np.float64))
        out[ln] = res
    return out, bool(pinfo.get("guessed", False))


def cam_stats(gc, lc, m, brain):
    def ok(a): return a.max() - a.min() > 1e-12
    r = float(np.corrcoef(gc.ravel(), lc.ravel())[0, 1]) if ok(gc) and ok(lc) else np.nan
    d = dict(r_gc_lc=r, flat_gc=not ok(gc), flat_lc=not ok(lc), gt_px=int(m.sum()), brain_px=int(brain.sum()))
    for nm, a in (("gc", gc), ("lc", lc)):
        tot = a.sum()
        d[f"mass_in_gt_{nm}"] = float(a[m].sum() / tot) if tot > 0 else np.nan
        d[f"hit_{nm}"] = float(m.flat[int(np.argmax(a))]) if tot > 0 else np.nan
    return d


def norm01(a):
    return ((a - a.min()) / (a.max() - a.min() + 1e-8)).astype(np.float16)


# ---------------------------------------------------------------- stages
def stage_prep(dev, runs):
    _, p2f = list_patient_files(); _, val, _ = original_split(p2f)
    models = {(a, s): load_model(a, s, runs, dev) for a, s in SEL}
    zs = {k: [] for k in models}; ys = {k: [] for k in models}
    for i, pid in enumerate(sorted(val)):
        vol, gt, _ = load_patient(pid, p2f)
        for k, m in models.items():
            z = logits_wt(m, vol, dev).cpu().numpy()
            rel = gt | (expit(z) > 0.01)                    # same voxel set as the foreground ECE
            zs[k].append(z[rel]); ys[k].append(gt[rel])
        log(f"T-fit: validation patient {i + 1}/{len(val)}")
    temps = {}
    for (a, s) in models:
        z = np.concatenate(zs[(a, s)]).astype(np.float64); y = np.concatenate(ys[(a, s)]).astype(np.float64)
        if z.size > 4_000_000:
            idx = np.random.default_rng(0).choice(z.size, 4_000_000, replace=False); z, y = z[idx], y[idx]
        nll = lambda lt: float(np.mean(np.logaddexp(0, z / np.exp(lt)) - y * z / np.exp(lt)))
        r = optimize.minimize_scalar(nll, bounds=(-3, 3), method="bounded")
        temps[f"{a}_s{s}"] = dict(T=float(np.exp(r.x)), nll_T1=nll(0.0), nll_T=float(r.fun), n_vox=int(z.size), at_bound=bool(abs(r.x) > 2.95))
        log(f"T {a}_s{s}: {temps[f'{a}_s{s}']}")
    json.dump(temps, open(f"{AOUT}/temps.json", "w"), indent=1)
    sl = gate_slices(val, p2f)
    json.dump(dict(seed=GATE_SEED, n=len(sl), rule="validation brain slices (brain voxels >= 576), random sample",
                   slices=sl), open(f"{AOUT}/cbam_gate_slices.json", "w"))
    for s in (0, 1, 2):
        g = compute_gates(models[("darunet", s)], sl, p2f, dev)
        torch.save(g, f"{AOUT}/cbam_gates_s{s}.pt")
        log(f"gates darunet_s{s}: n={g['n']} sa={np.round(g['sa'], 4).tolist()} ca_mean={[round(float(c.mean()), 4) for c in g['ca']]}")
    log("PREP DONE")


def stage_timing(dev, runs):
    from torch.utils.flop_counter import FlopCounterMode
    _, p2f = list_patient_files(); _, _, test = original_split(p2f)
    vols = [load_patient(pid, p2f)[0].to(dev) for pid in test[:6]]
    sync = (lambda: torch.cuda.synchronize(dev)) if dev.type == "cuda" else (lambda: None)
    rows = []
    for a in CORE + ["darunet_noaspp", "darunet_nocbam"]:
        try:
            m = load_model(a, 0, runs, dev)
        except FileNotFoundError as e:
            log(e); continue
        x1 = torch.zeros(1, 4, *vols[0].shape[1:3], device=dev)
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            m(x1)
        for v in vols[:2]: logits_wt(m, v, dev)
        sync()
        if dev.type == "cuda": torch.cuda.reset_peak_memory_stats(dev)
        ts = []
        for _ in range(3):
            for v in vols:
                t0 = time.perf_counter(); logits_wt(m, v, dev); sync(); ts.append(time.perf_counter() - t0)
        Z = vols[0].shape[-1]
        rows.append(dict(arch=a, params=sum(p.numel() for p in m.parameters()), gflops_per_slice=fc.get_total_flops() / 1e9,
                         sec_per_volume=float(np.mean(ts)), sd_sec=float(np.std(ts)), ms_per_slice=1000 * float(np.mean(ts)) / Z,
                         slices_per_s=Z / float(np.mean(ts)), peak_mem_gb=torch.cuda.max_memory_allocated(dev) / 1e9 if dev.type == "cuda" else np.nan,
                         batch=BS, amp=dev.type == "cuda", n_volumes=len(ts), gpu=torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"))
        log(rows[-1]); del m
        if dev.type == "cuda": torch.cuda.empty_cache()
    pd.DataFrame(rows).to_csv(f"{AOUT}/timing.csv", index=False)
    log("TIMING DONE")


def stage_quality():
    torch.set_num_threads(1)
    _, p2f = list_patient_files(); _, _, test = original_split(p2f)
    path = f"{AOUT}/quality.csv"
    done = set(pd.read_csv(path).patient) if os.path.exists(path) else set()
    for i, pid in enumerate(test):
        if pid in done: continue
        vol, _, _ = load_patient(pid, p2f); bm = K.slice_brain_mask(vol)
        rows = []
        for shift, sev in K.CONDITIONS[1:]:
            c = K.apply_shift(vol, shift, sev, pid)
            r = dict(patient=pid, shift=shift, severity=sev, psnr=K.robust_psnr(vol, c, bm), nrmse=K.nrmse(vol, c, bm))
            try: r["com_shift_vox"] = float(K.com_shift(vol, c))
            except Exception: r["com_shift_vox"] = np.nan
            rows.append(r)
        append_csv(path, rows); log(f"quality {i + 1}/{len(test)}")
    log("QUALITY DONE")


def stage_main(dev, runs, part, nparts):
    _, p2f = list_patient_files(); _, _, test = original_split(p2f)
    mine = [p for i, p in enumerate(test) if i % nparts == part]
    temps = json.load(open(f"{AOUT}/temps.json"))
    gates = {s: torch.load(f"{AOUT}/cbam_gates_s{s}.pt", weights_only=False) for s in (0, 1, 2)}
    models = {(a, s): load_model(a, s, runs, dev) for a, s in SEL}
    n_drop = set_mc(models[("darunet", 0)], False)
    log(f"part {part}: {len(mine)} patients | models {sorted(models)} | DAR dropout layers {n_drop}")
    os.makedirs(f"{AOUT}/qual", exist_ok=True); os.makedirs(f"{AOUT}/cam_maps", exist_ok=True)
    done_f = f"{AOUT}/done_part{part}.txt"
    done = {int(x) for x in open(done_f).read().split()} if os.path.exists(done_f) else set()
    cam_save = set(test[:N_CAM_SAVE])
    for i, pid in enumerate(mine):
        if pid in done: continue
        t0 = time.time()
        vol, gt, bm = load_patient(pid, p2f)
        tf = gt.sum((1, 2)) == 0
        vols = {c: K.apply_shift(vol, c[0], c[1], pid) for c in S3}
        R = {k: [] for k in ("ablation", "mc", "tscale", "cam")}
        # A. frozen scale-preserving ablation, DAR-UNet seeds 0-2
        for s in (0, 1, 2):
            m = models[("darunet", s)]
            for var in VARIANTS:
                hs = apply_variant(m, var, gates[s], dev)
                try:
                    for c in S3:
                        p = probs_np(m, vols[c], dev)
                        R["ablation"].append(dict(patient=pid, seed=s, variant=var, shift=c[0], severity=c[1],
                                                  **overlap(p > 0.5, gt, tf), **calib(p, gt)))
                finally:
                    for h in hs: h.remove()
        # B. MC dropout, DAR-UNet seeds 0-2 (all Dropout2d layers: residual blocks 0.35 + ASPP 0.3)
        gt_t = torch.from_numpy(gt).to(dev)
        for s in (0, 1, 2):
            m = models[("darunet", s)]; set_mc(m, True)
            try:
                for c in MC_CONDS:
                    s1 = torch.zeros(gt.shape, device=dev); s2 = torch.zeros_like(s1); se = torch.zeros_like(s1)
                    for k in range(N_MC):
                        torch.manual_seed(hseed("mc", pid, s, c[0], c[1], k))
                        p = torch.sigmoid(logits_wt(m, vols[c], dev))
                        s1 += p; s2 += p * p; se += bin_ent(p)
                    mean = s1 / N_MC; var = (s2 / N_MC - mean ** 2).clamp_min(0); ent = bin_ent(mean); mi = ent - se / N_MC
                    rel = gt_t | (mean > 0.01)
                    pm = mean.cpu().numpy()
                    R["mc"].append(dict(patient=pid, seed=s, shift=c[0], severity=c[1], n_pass=N_MC,
                                        var_fg=float(var[rel].mean()), mi_fg=float(mi[rel].mean()), ent_fg_mean=float(ent[rel].mean()),
                                        n_fg_mc=int(rel.sum()), **overlap(pm > 0.5, gt, tf),
                                        **{f"{k}_mcmean": v for k, v in calib(pm, gt).items()}))
            finally:
                set_mc(m, False)
        # C. temperature scaling (fit on clean validation) + connected-component filtering + qualitative slices
        keep = {}
        for a, s in SEL:
            m = models[(a, s)]; T = temps[f"{a}_s{s}"]["T"]
            for c in S3:
                z = logits_wt(m, vols[c], dev).cpu().numpy()
                p0, pT, pred = expit(z), expit(z / T), z > 0
                r = dict(patient=pid, arch=a, seed=s, shift=c[0], severity=c[1], T=T, **overlap(pred, gt, tf))
                r.update({f"{k}_raw": v for k, v in calib(p0, gt).items()})
                r.update({f"{k}_ts": v for k, v in calib(pT, gt).items()})
                r.update(ece_brain_raw=ece_mask(p0, gt, bm), ece_brain_ts=ece_mask(pT, gt, bm))
                k100, klcc, fp_dis, ncomp = cca(pred, gt)
                r.update(n_comp=ncomp, fp_disjoint=fp_dis)
                for tag, pr in ((f"cca{CCA_MIN}", k100), ("lcc", klcc)):
                    o = overlap(pr, gt, tf)
                    r.update({f"{k}_{tag}": o[k] for k in ("dice", "prec", "sens", "fp", "fp_tf")})
                R["tscale"].append(r)
                if s == 0 and c in MC_CONDS:
                    keep[(a, c)] = pred
        zt = int(np.argmax(gt.sum((1, 2))))
        cand = np.where(tf & (bm.sum((1, 2)) >= MIN_BRAIN))[0]
        dn = keep[("darunet", ("Noise", 3))]
        zf = int(cand[np.argmax(dn[cand].sum((1, 2)))]) if cand.size else -1
        zz = [zt] + ([zf] if zf >= 0 else [])
        q = dict(z=np.array(zz), gt=gt[zz])
        for c in MC_CONDS:
            q[f"flair_{c[0]}{c[1]}"] = vols[c][0][..., zz].permute(2, 0, 1).numpy().astype(np.float16)
            for a in CORE:
                q[f"pred_{a}_{c[0]}{c[1]}"] = keep[(a, c)][zz]
        np.savez_compressed(f"{AOUT}/qual/p{pid}.npz", **q)
        # D. Grad-CAM / Layer-CAM agreement and attribution mass inside the tumour
        top2 = [int(z) for z in np.argsort(gt.sum((1, 2)))[-2:][::-1] if gt[z].sum() > 0]
        maps_out = {}
        for a, s in SEL:
            m = models[(a, s)]; layers = cam_layers(m, a)
            for c in S3:
                for z in top2:
                    x = vols[c][..., z].unsqueeze(0).to(dev)
                    g = torch.from_numpy(gt[z]).float().to(dev)
                    maps, guessed = cam_maps(m, layers, x, g)
                    for ln, (gc, lc) in maps.items():
                        R["cam"].append(dict(patient=pid, arch=a, seed=s, shift=c[0], severity=c[1], z=z, layer=ln,
                                             pad_guessed=guessed, **cam_stats(gc, lc, gt[z], bm[z])))
                        if pid in cam_save and s == 0 and z == top2[0] and c in (("Clean", 0), ("Noise", 3)):
                            maps_out[f"{a}_{c[0]}{c[1]}_{ln}_gc"] = norm01(gc); maps_out[f"{a}_{c[0]}{c[1]}_{ln}_lc"] = norm01(lc)
        if maps_out:
            maps_out["z"] = np.array(top2[0]); maps_out["gt"] = gt[top2[0]]
            maps_out["flair_Clean0"] = vols[("Clean", 0)][0, :, :, top2[0]].numpy().astype(np.float16)
            maps_out["flair_Noise3"] = vols[("Noise", 3)][0, :, :, top2[0]].numpy().astype(np.float16)
            np.savez_compressed(f"{AOUT}/cam_maps/p{pid}.npz", **maps_out)
        for k, rows in R.items():
            append_csv(f"{AOUT}/{k}_part{part}.csv", rows)
        with open(done_f, "a") as f:
            f.write(f"{pid}\n")
        log(f"part {part}: patient {pid} done ({i + 1}/{len(mine)}) in {time.time() - t0:.0f} s")
    log(f"MAIN PART {part} DONE")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["prep", "timing", "quality", "main"])
    ap.add_argument("--gpu", type=int, default=0); ap.add_argument("--part", type=int, default=0); ap.add_argument("--nparts", type=int, default=2)
    a = ap.parse_args()
    os.makedirs(AOUT, exist_ok=True)
    torch.backends.cudnn.benchmark = False
    dev = torch.device(f"cuda:{a.gpu}" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda": torch.cuda.set_device(dev)
    runs = find_runs()
    assert K.RESTRICT_TO_BRAIN, "v2.1 analyses expect the brain-restricted engine"
    if a.stage == "prep": stage_prep(dev, runs)
    elif a.stage == "timing": stage_timing(dev, runs)
    elif a.stage == "quality": stage_quality()
    else: stage_main(dev, runs, a.part, a.nparts)
