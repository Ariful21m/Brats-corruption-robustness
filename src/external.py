"""External validation (v2.1 study).
E1 = BraTS 2021 Task 1 training cases that are not BraTS 2020 cases;  E2 = BraTS-Africa glioma (95 cases).
Stages (python -m src.external --stage ...):
  gaten  Gate N: recover how the h5 slices were made from the BraTS 2020 NIfTI files (case mapping, orientation,
         channel order, intensity normalisation, labels) and check it functionally with the seed-0 models (GPU)
  audit  index the BraTS 2021 tar files; content-based overlap audit against all 369 BraTS 2020 cases (CPU)
  qindex no-reference quality indices of the internal test set, clean and under Resolution/Motion/Noise S1-S3 (CPU)
  infer  convert each external case exactly like the h5 data and run the 15 core models + seed ensembles,
         with the same metric code as the main evaluation (src.evaluate); resumable; time guard (GPU)"""
import os, re, glob, gzip, json, time, argparse, tarfile, multiprocessing as mp
import numpy as np, pandas as pd, torch, torch.nn.functional as F, nibabel as nib
from nibabel.orientations import io_orientation, ornt_transform, apply_orientation, aff2axcodes
from concurrent.futures import ProcessPoolExecutor
from . import config as C, data as D, models as M, corruptions as K, evaluate as E

XOUT = f"{C.OUT}/external"
INP = os.environ.get("BTS_INPUT", "/kaggle/input")
MODS = ["flair", "t1", "t1ce", "t2"]
OPS = [(t, k, zf) for zf in (False, True) for t in (False, True) for k in range(4)]   # 16 array orientations
RX21 = re.compile(r"(BraTS2021_\d{5})_(flair|t1ce|t1|t2|seg)\.nii(\.gz)?$")
AFR = (("-t2f.nii", "flair"), ("-t1n.nii", "t1"), ("-t1c.nii", "t1ce"), ("-t2w.nii", "t2"), ("-seg.nii", "seg"))
R_DUP, R_SKIP, TOPK = 0.90, 0.97, 3         # overlap audit: same-patient threshold, inference cut-off, candidates


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------ data sources
def find_brats20():
    """BraTS 2020 training cases (NIfTI): every folder BraTS20_Training_NNN, wherever the dataset puts it; {} if absent."""
    cases = {}
    for cd in sorted(glob.glob(f"{INP}/**/BraTS20_Training_[0-9][0-9][0-9]", recursive=True)):
        if not os.path.isdir(cd) or os.path.basename(cd) in cases: continue
        ent = {}
        for f in os.listdir(cd):
            fl = f.lower()
            for m in ("flair", "t1ce", "t1", "t2"):
                if fl.endswith(f"_{m}.nii") or fl.endswith(f"_{m}.nii.gz"):
                    ent[m] = f"{cd}/{f}"; break
            else:
                if "seg" in fl and fl.endswith((".nii", ".nii.gz")): ent["seg"] = f"{cd}/{f}"
        if all(k in ent for k in MODS + ["seg"]): cases[os.path.basename(cd)] = ent
    return cases


def find_africa():
    """BraTS-Africa glioma cases (case folders BraTS-SSA-*); the 'other neoplasms' group is never used."""
    dirs = [d for d in sorted(glob.glob(f"{INP}/**/BraTS-SSA-*", recursive=True)) if os.path.isdir(d)]
    gl = [d for d in dirs if "glioma" in d.lower()]
    dirs = gl if gl else [d for d in dirs if "other" not in d.lower()]
    cases = {}
    for cd in dirs:
        ent = {}
        for f in os.listdir(cd):
            for tag, m in AFR:
                if f.lower().endswith(tag) or f.lower().endswith(tag + ".gz"): ent[m] = f"{cd}/{f}"
        if all(k in ent for k in MODS + ["seg"]): cases.setdefault(os.path.basename(cd), ent)
    return cases


def index_brats21():
    """Every BraTS 2021 image/label file, read straight from the .tar archives (or from extracted folders)."""
    rows = []
    for tp in sorted(glob.glob(f"{INP}/**/BraTS2021_*.tar", recursive=True)):
        try:
            with tarfile.open(tp, "r:") as tf:
                for m in tf:
                    r = RX21.search(m.name) if m.isfile() else None
                    if r: rows.append(dict(case=r.group(1), mod=r.group(2), tar=tp, offset=m.offset_data, size=m.size,
                                           gz=m.name.endswith(".gz")))
        except Exception as ex:
            log(f"index: cannot read {tp}: {ex!r}")
    for f in sorted(glob.glob(f"{INP}/**/BraTS2021_?????_*.nii*", recursive=True)):
        r = RX21.search(f)
        if r: rows.append(dict(case=r.group(1), mod=r.group(2), tar=f, offset=-1, size=-1, gz=f.endswith(".gz")))
    df = pd.DataFrame(rows, columns=["case", "mod", "tar", "offset", "size", "gz"]).drop_duplicates(["case", "mod"])
    full = df.groupby("case")["mod"].nunique()
    return df[df.case.isin(full[full == 5].index)]


def entries21(idx, case):
    g = idx[idx.case == case]
    return {r.mod: (r.tar, int(r.offset), int(r.size), bool(r.gz)) for r in g.itertuples()}


def load_nii(src):
    if isinstance(src, str): return nib.load(src)
    tar, off, size, gz = src
    if off < 0: return nib.load(tar)
    with open(tar, "rb") as f:
        f.seek(off); b = f.read(size)
    return nib.Nifti1Image.from_bytes(gzip.decompress(b) if gz else b)


# ------------------------------------------------------------------ geometry and intensity
def to_ref(img, ref_ornt):
    a = np.asanyarray(img.dataobj)
    return apply_orientation(a, ornt_transform(io_orientation(img.affine), ref_ornt))


def apply_op(a, op):
    t, k, zf = op
    if t: a = np.swapaxes(a, 0, 1)
    a = np.rot90(a, k, axes=(0, 1))
    if zf: a = a[:, :, ::-1]
    return np.ascontiguousarray(a)


def _safe(sd): return np.where(sd > 0, sd, 1.0)


def _slice_brain(x, bg0):                    # x (4,H,W,Z); brain-only statistics per slice and channel
    b = x != 0; n = b.sum((1, 2), keepdims=True)
    m = np.where(n > 0, (x * b).sum((1, 2), keepdims=True) / np.maximum(n, 1), 0.0)
    v = np.where(n > 0, (((x - m) * b) ** 2).sum((1, 2), keepdims=True) / np.maximum(n, 1), 0.0)
    out = np.where(n > 0, (x - m) / _safe(np.sqrt(v)), 0.0)
    return np.where(b, out, 0.0) if bg0 else out


def _vol_brain(x, bg0):
    b = x != 0; out = np.empty_like(x)
    for c in range(x.shape[0]):
        v = x[c][b[c]]; m, sd = (v.mean(), v.std()) if v.size else (0.0, 1.0)
        out[c] = (x[c] - m) / (sd if sd > 0 else 1.0)
    return np.where(b, out, 0.0) if bg0 else out


NORMS = {
    "slice_zscore_all":   lambda x: (x - x.mean((1, 2), keepdims=True)) / _safe(x.std((1, 2), keepdims=True)),
    "slice_zscore_all_ddof1": lambda x: (x - x.mean((1, 2), keepdims=True)) / _safe(x.std((1, 2), keepdims=True, ddof=1)),
    "volume_zscore_all":  lambda x: (x - x.mean((1, 2, 3), keepdims=True)) / _safe(x.std((1, 2, 3), keepdims=True)),
    "slice_zscore_brain": lambda x: _slice_brain(x, False),
    "slice_zscore_brain_bg0": lambda x: _slice_brain(x, True),
    "volume_zscore_brain": lambda x: _vol_brain(x, False),
    "volume_zscore_brain_bg0": lambda x: _vol_brain(x, True),
    "slice_zscore_joint": lambda x: (x - x.mean((0, 1, 2), keepdims=True)) / _safe(x.std((0, 1, 2), keepdims=True)),
    "slice_minmax": lambda x: (x - x.min((1, 2), keepdims=True)) / _safe(x.max((1, 2), keepdims=True) - x.min((1, 2), keepdims=True)),
    "volume_minmax": lambda x: (x - x.min((1, 2, 3), keepdims=True)) / _safe(x.max((1, 2, 3), keepdims=True) - x.min((1, 2, 3), keepdims=True)),
    "raw": lambda x: x,
}


def raw_stack(entries, T, ref_ornt, channels=None):
    return np.stack([apply_op(to_ref(load_nii(entries[m]), ref_ornt).astype(np.float64), T["op"]) for m in (channels or T["channels"])])


def convert(entries, T, channels=None, fix=None):
    """NIfTI case -> exactly the h5 representation: (4,H,W,Z) float32 image, (H,W,Z) label map.
    fix: extra array re-orientation for a cohort whose headers disagree with BraTS 2020 (set by the audit)."""
    ref = np.array(T["ref_ornt"])
    x = NORMS[T["norm"]](raw_stack(entries, T, ref, channels)).astype(np.float32)
    seg = np.rint(apply_op(to_ref(load_nii(entries["seg"]), ref), T["op"])).astype(np.int16)
    if fix is not None and tuple(fix) != (False, 0, False):
        x = np.stack([apply_op(c, tuple(fix)) for c in x]); seg = apply_op(seg, tuple(fix))
    return x, seg


def raw_flair_seg(entries, T, fix=None):
    """FLAIR (raw intensities) and label map in the h5 array orientation; brain = non-zero FLAIR (skull-stripped data)."""
    ref = np.array(T["ref_ornt"])
    f = apply_op(to_ref(load_nii(entries["flair"]), ref).astype(np.float32), T["op"])
    seg = apply_op(np.rint(to_ref(load_nii(entries["seg"]), ref)).astype(np.int16), T["op"])
    if fix is not None and tuple(fix) != (False, 0, False):
        f, seg = apply_op(f, tuple(fix)), apply_op(seg, tuple(fix))
    return f, seg


def orientation_fix(keys, get, T, ref_mask, n=6):
    """Header-independent check: which array re-orientation makes the external brain masks overlap the BraTS 2020
    template-space brain mask best? Identity unless another orientation wins clearly (Dice + 0.05) in most cases."""
    ident, votes, best = (False, 0, False), [], []
    for c in keys[:n]:
        f, _ = raw_flair_seg(get(c), T); bm = f != 0
        sc = {}
        for op in OPS:
            b = apply_op(bm, op)
            if b.shape == ref_mask.shape: sc[op] = float(2 * (b & ref_mask).sum() / max(b.sum() + ref_mask.sum(), 1))
        top = max(sc, key=sc.get); best.append(round(sc.get(ident, 0.0), 3))
        votes.append(top if sc[top] > sc.get(ident, 0.0) + 0.05 else ident)
    op = max(set(votes), key=votes.count) if votes else ident
    return (op if votes.count(op) > len(votes) / 2 else ident), best


def seg_regions(seg):                         # BraTS 2020/2021 labels 1/2/4; BraTS-Africa (2023 convention) 1/2/3
    et = (seg == 4) | (seg == 3)
    return np.stack([seg > 0, (seg == 1) | et, et])


def corr(a, b):
    a = a.ravel() - a.mean(); b = b.ravel() - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else 0.0


_IMM = torch.tensor([[1., -2., 1.], [-2., 4., -2.], [1., -2., 1.]])


def quality_index(x, bm, erode=3):
    """No-reference image-quality indices of a (4,H,W,Z) volume, per channel, inside the brain eroded by `erode` voxels
    in-plane (so the brain/background edge does not count). Both are divided by the intensity SD inside that region:
      qgrad  = RMS in-plane intensity gradient   (falls with blur / low resolution, rises with noise)
      qnoise = Immerkaer noise SD estimate         (rises with noise; Immerkaer 1996, Laplacian-difference kernel)
    The same function is used for the internal test set, the synthetic conditions and both external cohorts."""
    x = torch.as_tensor(x).float(); bm = torch.as_tensor(bm).to(x.device)
    zz = torch.nonzero(bm.any(0).any(0)).flatten()
    if zz.numel() == 0: return {f"q{k}_{nm}": float("nan") for nm in C.IMG_CHANNELS for k in ("grad", "noise")}
    hh, ww = torch.nonzero(bm.any(1).any(1)).flatten(), torch.nonzero(bm.any(0).any(1)).flatten()
    pad, (H, W) = erode + 1, bm.shape[:2]
    h0, h1 = max(hh.min().item() - pad, 0), min(hh.max().item() + 1 + pad, H)
    w0, w1 = max(ww.min().item() - pad, 0), min(ww.max().item() + 1 + pad, W)
    x = x[:, h0:h1, w0:w1][..., zz].permute(3, 0, 1, 2).contiguous()    # (Z,4,h,w): brain bounding box, brain slices
    m = bm[h0:h1, w0:w1][..., zz].permute(2, 0, 1)[:, None].float()
    me = 1 - F.max_pool2d(1 - m, 2 * erode + 1, 1, erode)                # (Z,1,H,W) eroded brain, 0/1
    n = me.sum()
    out = {}
    if n < 1000: return {f"q{k}_{nm}": float("nan") for nm in C.IMG_CHANNELS for k in ("grad", "noise")}
    mx, my = me[:, :, 1:] * me[:, :, :-1], me[:, :, :, 1:] * me[:, :, :, :-1]
    mi = me[:, :, 1:-1, 1:-1]
    mean = (x * me).sum((0, 2, 3)) / n
    sd = torch.sqrt((((x - mean[None, :, None, None]) ** 2) * me).sum((0, 2, 3)) / n).clamp_min(1e-6)
    g2 = ((x[:, :, 1:] - x[:, :, :-1]) ** 2 * mx).sum((0, 2, 3)) / mx.sum() + ((x[:, :, :, 1:] - x[:, :, :, :-1]) ** 2 * my).sum((0, 2, 3)) / my.sum()
    r = F.conv2d(x.reshape(-1, 1, *x.shape[2:]), _IMM.to(x.device)[None, None]).reshape(x.shape[0], 4, x.shape[2] - 2, x.shape[3] - 2)
    sig = np.sqrt(np.pi / 2) / 6 * (r.abs() * mi).sum((0, 2, 3)) / mi.sum()
    for c, nm in enumerate(C.IMG_CHANNELS):
        out[f"qgrad_{nm}"], out[f"qnoise_{nm}"] = float(torch.sqrt(g2[c]) / sd[c]), float(sig[c] / sd[c])
    return out


def stage_qindex():
    """Quality indices of the 74 internal test volumes, clean and under the three corruptions that change sharpness or noise
    (Resolution, Motion, Noise; S1-S3; v2.1 engine), so the external cohorts can be placed on the synthetic severity
    scale. CPU, one core, runs beside the GPU analyses."""
    torch.set_num_threads(1)
    _, p2f = D.list_patient_files(); _, _, te = D.original_split(p2f)
    path = f"{XOUT}/qindex_internal.csv"
    done = set(pd.read_csv(path).patient) if os.path.exists(path) else set()
    conds = [("Clean", 0)] + [(sh, sv) for sh in ("Resolution", "Motion", "Noise") for sv in (1, 2, 3)]
    for i, pid in enumerate(te):
        if pid in done: continue
        vol = torch.from_numpy(D.load_volume(pid, p2f)[0]); bm = K.slice_brain_mask(vol); rows = []
        for sh, sv in conds:
            v = vol if sh == "Clean" else K.apply_shift(vol, sh, sv, pid)
            rows.append(dict(patient=pid, shift=sh, sev=sv, **quality_index(v, bm)))
        E.append(pd.DataFrame(rows), path)
        if (i + 1) % 10 == 0: log(f"qindex: {i + 1}/{len(te)} test patients")
    log("QINDEX DONE")


# ------------------------------------------------------------------ Gate N
def stage_gaten(dev):
    os.makedirs(XOUT, exist_ok=True)
    b20 = find_brats20(); keys = sorted(b20)
    log(f"BraTS 2020 NIfTI cases: {len(keys)}")
    _, p2f = D.list_patient_files(); tr, va, te = D.original_split(p2f)
    ref_aff = nib.load(b20[keys[0]]["flair"]).affine; ref_ornt = io_orientation(ref_aff)
    pids = sorted(te)[:5]
    h5 = {pid: D.load_volume(pid, p2f) for pid in pids}
    zs = NORMS["slice_zscore_all"]
    # 1) case mapping + orientation from FLAIR (h5 channel 0 is FLAIR, checked again in step 2)
    def best_op(case, hv):
        f = to_ref(load_nii(b20[case]["flair"]), ref_ornt).astype(np.float64)
        sc = [(corr(zs(apply_op(f, op)[None])[0], hv[0]), op) for op in OPS if apply_op(f, op).shape == hv[0].shape]
        return max(sc) if sc else (-1.0, None)
    prof = None
    mapping = {}
    for pid in pids:
        hv, hm = h5[pid][0], h5[pid][1]; case = f"BraTS20_Training_{pid:03d}"
        r, op = best_op(case, hv) if case in b20 else (-1.0, None)
        if r < 0.99:                          # numbering differs: rank all cases by brain- and tumour-area profiles along z
            if prof is None:
                log("Gate N: direct case numbering failed; building z-profiles of all BraTS 2020 cases")
                prof = {c: (to_ref(load_nii(b20[c]["flair"]), ref_ornt) != 0).sum((0, 1)).astype(float) for c in keys}
                tprof = {c: (to_ref(load_nii(b20[c]["seg"]), ref_ornt) > 0).sum((0, 1)).astype(float) for c in keys}
            hb = K.slice_brain_mask(torch.from_numpy(hv)).sum((0, 1)).numpy().astype(float)
            ht = (hm > 0).any(0).sum((0, 1)).astype(float)
            sc = lambda c: max(corr(prof[c], hb) + corr(tprof[c], ht), corr(prof[c][::-1], hb) + corr(tprof[c][::-1], ht))
            cands = sorted((c for c in keys if len(prof[c]) == len(hb)), key=lambda c: -sc(c))[:15]
            r, op, case = max((best_op(c, hv) + (c,) for c in cands), key=lambda t: t[0])
        mapping[pid] = dict(case=case, r=r, op=op)
        log(f"Gate N map: h5 volume {pid} -> {case} (FLAIR r = {r:.5f}, op = {op})")
    good = {pid: v for pid, v in mapping.items() if v["r"] > 0.99}
    votes = pd.Series([tuple(v["op"]) for v in good.values()]).value_counts()
    assert len(votes) and votes.iloc[0] >= 3, f"mapping/orientation not consistent: {mapping}"
    op = votes.index[0]; pids = [pid for pid, v in good.items() if tuple(v["op"]) == op]
    # 2) channel order
    pid0 = pids[0]; hv = h5[pid0][0]; ent = b20[mapping[pid0]["case"]]
    raws = {m: apply_op(to_ref(load_nii(ent[m]), ref_ornt).astype(np.float64), op) for m in MODS}
    channels = []
    for c in range(4):
        sc = {m: corr(zs(raws[m][None])[0], hv[c]) for m in MODS}
        channels.append(max(sc, key=sc.get)); log(f"Gate N channel {c}: {channels[-1]} ({sc[channels[-1]]:.5f})")
    assert sorted(channels) == sorted(MODS), channels
    # 3) intensity normalisation: exact comparison over all voxels of 5 patients
    T = dict(op=list(op), channels=channels, ref_ornt=ref_ornt.tolist(), ref_axcodes="".join(aff2axcodes(ref_aff)))
    raw = {pid: raw_stack(b20[mapping[pid]["case"]], T, ref_ornt) for pid in pids}
    errs = {name: max(float(np.abs(fn(raw[pid]).astype(np.float32) - h5[pid][0]).max()) for pid in pids)
            for name, fn in NORMS.items()}
    del raw
    ranked = sorted(errs, key=errs.get)
    for n in ranked[:5]: log(f"Gate N normalisation {n:26s} max |error| = {errs[n]:.3e}")
    # 4) labels
    lab = {}
    for c, l in ((0, 1), (1, 2), (2, 4)):
        seg = np.rint(apply_op(to_ref(load_nii(b20[mapping[pid0]["case"]]["seg"]), ref_ornt), op))
        g = h5[pid0][1][c] > 0; s = seg == l
        lab[c] = 2 * (g & s).sum() / max(g.sum() + s.sum(), 1)
    log(f"Gate N labels (h5 channel -> seg label Dice): { {k: round(float(v), 4) for k, v in lab.items()} }")
    # 5) reference brain mask (registered template space) for orientation checks of external cohorts
    ref_mask = np.mean([K.slice_brain_mask(torch.from_numpy(D.load_volume(p, p2f)[0])).numpy() for p in sorted(tr)[:20]], 0) > 0.5
    np.save(f"{XOUT}/ref_brain_mask.npy", ref_mask)
    # 6) functional check with the seed-0 models: NIfTI-converted input vs h5 input, same h5 ground truth
    runs = E.find_runs(); models = {a: M.build(a, 3) for a in E.CORE}
    for a, m in models.items():
        m.load_state_dict(torch.load(runs[f"{a}_s0"], map_location="cpu", weights_only=True)); m.to(dev).eval()
    chosen, func = None, {}
    for name in ranked[:5]:
        T["norm"] = name; dd = []
        for pid in pids[:3]:
            x, _ = convert(b20[mapping[pid]["case"]], T)
            gt = torch.from_numpy(D.to_regions(h5[pid][1], C.CHMAP).astype(bool)).to(dev)
            for a, m in models.items():
                d = []
                for v in (x, h5[pid][0]):
                    p = E.probs(m, torch.from_numpy(v).permute(3, 0, 1, 2).contiguous(), dev)[0] > 0.5
                    tp = (p & gt[0]).sum().item(); d.append(2 * tp / max(p.sum().item() + gt[0].sum().item(), 1))
                dd.append(abs(d[0] - d[1]))
        func[name] = max(dd); log(f"Gate N functional check {name}: max |Dice(NIfTI) - Dice(h5)| = {func[name]:.5f}")
        if errs[name] < 1e-3 or func[name] <= 0.01:
            chosen = name; break
    T.update(norm=chosen, ok=chosen is not None, exact=bool(chosen and errs[chosen] < 1e-3), errors=errs, functional=func,
             labels={str(k): float(v) for k, v in lab.items()}, mapping={str(k): dict(case=v["case"], r=v["r"]) for k, v in mapping.items()})
    json.dump(T, open(f"{XOUT}/transform.json", "w"), indent=1, default=str)
    log(f"GATE N {'PASS' if T['ok'] else 'FAIL'}: norm = {chosen}, exact = {T['exact']}, op = {op}, channels = {channels}")


# ------------------------------------------------------------------ overlap audit
def flair_desc(entries, T, fix=None):
    """FLAIR z-scored inside the brain, whole-tumour mask; coarse pooled versions for the candidate search."""
    f, seg = raw_flair_seg(entries, T, fix)
    f = torch.from_numpy(f); bm = f != 0
    v = f[bm]; fz = torch.where(bm, (f - v.mean()) / (v.std() + 1e-6), torch.zeros_like(f))
    H, W, Z = f.shape; size = (max(H // 4, 1), max(W // 4, 1), max(Z // 5, 1))
    pool = lambda t: F.adaptive_avg_pool3d(t[None, None].float(), size)[0, 0].numpy().ravel().astype(np.float32)
    w = seg > 0
    fz2 = F.avg_pool3d(fz[None, None], 2)[0, 0].numpy()          # 2-voxel pooling: tolerant to sub-voxel re-registration
    return pool(fz), pool(torch.from_numpy(w)), fz2, w


def fine_sim(fa, wa, fb, wb):
    """FLAIR correlation (2-voxel pooled, inside either brain) and full-resolution whole-tumour Dice of two cases."""
    m = (fa != 0) | (fb != 0)
    return corr(fa[m], fb[m]), float(2 * (wa & wb).sum() / max(wa.sum() + wb.sum(), 1))


def stage_audit():
    """For every external case: the most similar BraTS 2020 case among the TOPK candidates of a coarse search, its FLAIR
    correlation r and tumour-mask Dice. Primary rule: r > R_DUP = the same patient (excluded). Inference runs on every case
    with r <= R_SKIP, so the primary rule and stricter/looser thresholds can all be applied afterwards without new runs."""
    torch.set_num_threads(1)                  # runs beside the GPU analyses; keep it to one core
    T = json.load(open(f"{XOUT}/transform.json")); assert T["ok"], "Gate N failed"
    idx = index_brats21(); idx.to_csv(f"{XOUT}/index_brats21.csv", index=False)
    b20, afr = find_brats20(), find_africa(); c21 = sorted(idx.case.unique()); k20 = sorted(b20)
    log(f"audit: BraTS 2020 {len(k20)} | BraTS 2021 {len(c21)} | BraTS-Africa glioma {len(afr)}")
    ref_mask = np.load(f"{XOUT}/ref_brain_mask.npy"); fixes = {}
    for cohort, keys, get in (("brats21", c21, lambda c: entries21(idx, c)), ("africa", sorted(afr), lambda c: afr[c])):
        op, d = orientation_fix(keys, get, T, ref_mask); fixes[cohort] = list(op)
        log(f"audit {cohort}: orientation fix {op} (brain-mask Dice with the template mask, as read: {d})")
    json.dump(fixes, open(f"{XOUT}/orientation_fix.json", "w"))
    F20, W20, FINE20 = [], [], []                  # BraTS 2020 read once; fine arrays kept in memory (~1.2 GB)
    for c in k20:
        a, b, fz2, w2 = flair_desc(b20[c], T); F20.append(a - a.mean()); W20.append(b)
        FINE20.append((fz2.astype(np.float16), np.packbits(w2), w2.shape))
    log(f"audit: BraTS 2020 descriptors done")
    F20 = np.stack(F20); F20 /= np.linalg.norm(F20, axis=1, keepdims=True) + 1e-9; W20 = np.stack(W20)
    rows = []
    for cohort, keys, get in (("brats21", c21, lambda c: entries21(idx, c)), ("africa", sorted(afr), lambda c: afr[c])):
        for i, c in enumerate(keys):
            try:
                a, b, fz, w = flair_desc(get(c), T, fixes[cohort])
                a = a - a.mean(); a /= np.linalg.norm(a) + 1e-9
                coarse = F20 @ a + 2 * W20 @ b / (W20.sum(1) + b.sum() + 1e-9)
                best = dict(r=-1.0, d=0.0, case="")
                for j in np.argsort(-coarse)[:TOPK]:
                    f16, wb, ws = FINE20[j]
                    w2 = np.unpackbits(wb, count=int(np.prod(ws))).reshape(ws).astype(bool)
                    r, d = fine_sim(fz, w, f16.astype(np.float32), w2)
                    if r > best["r"]: best = dict(r=r, d=d, case=k20[j])
                rows.append(dict(cohort=cohort, case=c, coarse_max=float(coarse.max()), best_2020=best["case"],
                                 r_fine=best["r"], dice_fine=best["d"], duplicate=best["r"] > R_DUP,
                                 retained=best["r"] <= R_DUP, infer=best["r"] <= R_SKIP, error=""))
            except Exception as ex:
                rows.append(dict(cohort=cohort, case=c, coarse_max=np.nan, best_2020="", r_fine=np.nan, dice_fine=np.nan,
                                 duplicate=False, retained=False, infer=False, error=repr(ex)))
            if (i + 1) % 100 == 0: log(f"  audit {cohort}: {i + 1}/{len(keys)}")
    df = pd.DataFrame(rows); df.to_csv(f"{XOUT}/cohorts.csv", index=False)
    for cohort, g in df.groupby("cohort"):
        d, n = g[g.duplicate], g[~g.duplicate & (g.error == "")]
        log(f"audit {cohort}: {len(g)} cases | duplicates of BraTS 2020: {len(d)} (distinct 2020 cases {d.best_2020.nunique()}; "
            f"min r {d.r_fine.min():.3f}, min Dice {d.dice_fine.min():.3f}) | retained {int(g.retained.sum())} "
            f"(max r {n.r_fine.max():.3f}, max Dice {n.dice_fine.max():.3f}) | to infer {int(g.infer.sum())} | errors {int((g.error != '').sum())}")
        log(f"audit {cohort}: r histogram " + str(np.histogram(g.r_fine.dropna(), bins=[-1, .5, .6, .7, .8, .85, .9, .95, .97, .99, 1.01])[0].tolist())
            + " for bins <.5 .5 .6 .7 .8 .85 .9 .95 .97 .99 1")
    log("AUDIT DONE")


# ------------------------------------------------------------------ inference
def stage_infer(dev, part, nparts, deadline):
    pool = ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context("spawn"))
    T = json.load(open(f"{XOUT}/transform.json")); assert T["ok"]
    coh = pd.read_csv(f"{XOUT}/cohorts.csv"); idx = pd.read_csv(f"{XOUT}/index_brats21.csv")
    ref_mask = torch.from_numpy(np.load(f"{XOUT}/ref_brain_mask.npy"))
    fixes = json.load(open(f"{XOUT}/orientation_fix.json"))
    afr = find_africa()
    a_cases = sorted(coh[(coh.cohort == "africa") & coh.infer].case)
    b_cases = list(np.random.default_rng(42).permutation(sorted(coh[(coh.cohort == "brats21") & coh.infer].case)))
    mine = ([("africa", c) for c in a_cases] + [("brats21", c) for c in b_cases])[part::nparts]
    rows_f, meta_f = f"{XOUT}/rows_part{part}.csv", f"{XOUT}/cases_part{part}.csv"
    done = set(map(tuple, pd.read_csv(rows_f, usecols=["cohort", "case"]).drop_duplicates().values)) if os.path.exists(rows_f) else set()
    runs = E.find_runs(); models = {}
    for a in E.CORE:
        for s in (0, 1, 2):
            m = M.build(a, 3); m.load_state_dict(torch.load(runs[f"{a}_s{s}"], map_location="cpu", weights_only=True))
            models[(a, s)] = m.to(dev).eval()
    log(f"part {part}: {len(mine)} cases ({len(done)} already done), {len(models)} models")
    pending = None
    def flush(p):
        rows, futs, meta = p
        for i, f in futs: rows[i]["hd95_wt"], rows[i]["assd_wt"] = f.result()
        E.append(pd.DataFrame(rows), rows_f); E.append(pd.DataFrame([meta]), meta_f)
    n = 0
    for cohort, case in mine:
        if (cohort, case) in done: continue
        if time.time() > deadline:
            log(f"TIME GUARD: part {part} stopped before {cohort}/{case}"); break
        t0 = time.time()
        try:
            ent = afr[case] if cohort == "africa" else entries21(idx, case)
            x, seg = convert(ent, T, None, fixes[cohort])
            assert x.shape[1:] == tuple(ref_mask.shape), f"shape {x.shape}"
        except Exception as ex:
            log(f"part {part}: SKIPPED {cohort}/{case}: {ex!r}")
            E.append(pd.DataFrame([dict(cohort=cohort, case=case, error=repr(ex))]), f"{XOUT}/errors_part{part}.csv"); continue
        vol = torch.from_numpy(x); gt = torch.from_numpy(seg_regions(seg)).to(dev)
        tf = gt[0].sum(dim=(0, 1)) == 0; bm_c = K.slice_brain_mask(vol); bm = bm_c.to(dev)
        meta = dict(cohort=cohort, case=case, labels=" ".join(map(str, np.unique(seg).tolist())), gt_wt=int(gt[0].sum().item()),
                    brain_frac=float(bm_c.float().mean()),
                    brain_overlap_ref=float(2 * (bm_c & ref_mask).sum() / max(bm_c.sum() + ref_mask.sum(), 1)),
                    **quality_index(vol.to(dev), bm))
        xin = vol.permute(3, 0, 1, 2).contiguous(); gbits, shape = np.packbits(gt[0].cpu().numpy()), tuple(gt.shape[1:])
        rows, futs = [], []
        for a in E.CORE:
            ps = []
            for s in (0, 1, 2):
                p = E.probs(models[(a, s)], xin, dev); ps.append(p); pb = p > 0.5
                r = dict(cohort=cohort, case=case, arch=a, seed=str(s), conv="p0.5"); r.update(E.row_metrics(p, pb, gt, tf, bm))
                rows.append(r); futs.append((len(rows) - 1, pool.submit(E.surface, np.packbits(pb[0].cpu().numpy()), gbits, shape)))
            P = torch.stack(ps); pm = P.mean(0); pb = pm > 0.5
            r = dict(cohort=cohort, case=case, arch=a, seed="ens", conv="p0.5"); r.update(E.row_metrics(pm, pb, gt, tf, bm))
            rel = gt[0] | (pm[0] > 0.01); r["var_fg"] = P[:, 0].var(0, unbiased=False)[rel].mean().item(); r["n_members"] = 3
            rows.append(r); del ps, P
        meta["sec"] = round(time.time() - t0, 1)
        if pending: flush(pending)
        pending = (rows, futs, meta); n += 1
        if n % 20 == 0: log(f"part {part}: {n} new cases, last {cohort}/{case} {meta['sec']} s")
    if pending: flush(pending)
    log(f"INFER PART {part} DONE ({n} new cases)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["gaten", "audit", "qindex", "infer"])
    ap.add_argument("--gpu", type=int, default=0); ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--nparts", type=int, default=2); ap.add_argument("--deadline", type=float, default=float("inf"))
    a = ap.parse_args(); os.makedirs(XOUT, exist_ok=True)
    dev = torch.device(f"cuda:{a.gpu}" if torch.cuda.is_available() else "cpu")
    if a.stage == "infer": stage_infer(dev, a.part, a.nparts, a.deadline)      # creates its process pool before CUDA
    else:
        if dev.type == "cuda": torch.cuda.set_device(dev)
        {"gaten": lambda: stage_gaten(dev), "audit": stage_audit, "qindex": stage_qindex}[a.stage]()
