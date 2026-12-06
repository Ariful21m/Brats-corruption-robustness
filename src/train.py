"""v2 unified training.  python -m src.train --arch darunet --seed 0 --gpu 0
Pilot timing: add --pilot_iters 120 (no checkpoints written)."""
import os, json, time, math, argparse, random
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from . import config as C, data as D, models as M

DS_W = [1.0, 0.5, 0.25, 0.125]

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.benchmark = False

def wif(_):
    s = torch.initial_seed() % 2**32; np.random.seed(s); random.seed(s)

class SliceDS(Dataset):
    def __init__(self, paths, flip=True): self.paths, self.flip = list(paths), flip
    def __len__(self): return len(self.paths)
    def __getitem__(self, i):
        img, msk = D.read_slice(self.paths[i])
        tgt = D.to_regions(msk, C.CHMAP).astype(np.float32)
        if self.flip and np.random.rand() < 0.5:            # left-right flip (H axis)
            img, tgt = img[:, ::-1, :], tgt[:, ::-1, :]
        return torch.from_numpy(np.ascontiguousarray(img)), torch.from_numpy(np.ascontiguousarray(tgt))

def seg_loss(logits, tgt):
    logits = logits.float()
    bce = F.binary_cross_entropy_with_logits(logits, tgt)
    p = torch.sigmoid(logits); dims = (0, 2, 3)
    dice = 1 - ((2 * (p * tgt).sum(dims) + 1e-5) / (p.sum(dims) + tgt.sum(dims) + 1e-5)).mean()
    return bce + dice

def build_val_cache(pids, p2f):
    out = []
    for pid in pids:
        vol, msk, _ = D.load_volume(pid, p2f)
        out.append((torch.from_numpy(vol).permute(3, 0, 1, 2).contiguous().half(),
                    D.to_regions(msk, C.CHMAP).astype(bool)))
    return out

@torch.no_grad()
def validate(model, cache, dev):
    model.eval(); res = []
    for img, tgt in cache:
        preds = []
        for z0 in range(0, img.shape[0], 32):
            with torch.amp.autocast("cuda"):
                out = model(img[z0:z0 + 32].to(dev).float())
            preds.append((out.float().sigmoid() > 0.5).cpu())
        p = torch.cat(preds).permute(1, 2, 3, 0).numpy()
        d = []
        for c in range(3):
            den = p[c].sum() + tgt[c].sum()
            d.append(2 * (p[c] & tgt[c]).sum() / den if den > 0 else 1.0)
        res.append(d)
    return np.array(res).mean(0)                              # WT, TC, ET volumetric Dice

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True); ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--gpu", type=int, default=0); ap.add_argument("--max_epochs", type=int, default=25)
    ap.add_argument("--min_epochs", type=int, default=8); ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--wd", type=float, default=1e-5)
    ap.add_argument("--bs", type=int, default=16); ap.add_argument("--neg_frac", type=float, default=0.5)
    ap.add_argument("--workers", type=int, default=2); ap.add_argument("--pilot_iters", type=int, default=0)
    ap.add_argument("--out", default=C.RUNS)
    a = ap.parse_args()
    dev = torch.device(f"cuda:{a.gpu}"); torch.cuda.set_device(dev); set_seed(a.seed)
    run = os.path.join(a.out, f"{a.arch}_s{a.seed}"); os.makedirs(run, exist_ok=True)
    if os.path.exists(f"{run}/done.json") and not a.pilot_iters:
        print("already finished:", run); return

    idx = pd.read_csv(f"{C.OUT}/slice_index.csv"); trn = idx[idx.split == "train"]
    pos = trn[trn.wt_vox > 0].path.tolist()
    neg = trn[(trn.wt_vox == 0) & (trn.brain_vox >= 576)].path.tolist()
    n_neg = int(a.neg_frac * len(neg)); iters = (len(pos) + n_neg) // a.bs
    files, p2f = D.list_patient_files(); tr, va, te = D.original_split(p2f)

    model = M.build(a.arch, 3).to(dev)
    nparams = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    total = a.max_epochs * iters; floor = 1e-6 / a.lr
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    scaler = torch.amp.GradScaler("cuda")
    start, best, bad, hist = 1, -1.0, 0, []
    if os.path.exists(f"{run}/last.pth") and not a.pilot_iters:
        ck = torch.load(f"{run}/last.pth", map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); scaler.load_state_dict(ck["scaler"])
        sched.load_state_dict(ck["sched"]); start, best, bad, hist = ck["epoch"] + 1, ck["best"], ck["bad"], ck["hist"]
        print(f"resumed at epoch {start}")
    val_cache = build_val_cache(va[:5] if a.pilot_iters else va, p2f)
    json.dump({**vars(a), "n_pos": len(pos), "n_neg_pool": len(neg), "n_neg_per_epoch": n_neg,
               "iters_per_epoch": iters, "params": nparams, "chmap": C.CHMAP}, open(f"{run}/config.json", "w"), indent=2)

    for ep in range(start, a.max_epochs + 1):
        rng = np.random.default_rng(a.seed * 1000 + ep)
        paths = pos + list(rng.choice(neg, n_neg, replace=False))
        g = torch.Generator(); g.manual_seed(a.seed * 1000 + ep)
        dl = DataLoader(SliceDS(paths), batch_size=a.bs, shuffle=True, drop_last=True, num_workers=a.workers,
                        pin_memory=True, generator=g, worker_init_fn=wif)
        model.train(); t0 = time.time(); tl, n, tw = 0.0, 0, None
        for it, (x, y) in enumerate(dl):
            if it == 20: torch.cuda.synchronize(dev); tw = time.time()
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                out = model(x)
            loss = sum(w * seg_loss(o, y) for w, o in zip(DS_W, out)) if isinstance(out, list) else seg_loss(out, y)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            tl += loss.item(); n += 1
            if a.pilot_iters and it + 1 >= a.pilot_iters:
                torch.cuda.synchronize(dev); per = (time.time() - tw) / (it + 1 - 20)
                v0 = time.time(); validate(model, val_cache, dev); vmin = (time.time() - v0) / 60 * len(va) / 5
                print(json.dumps(dict(arch=a.arch, params=nparams, sec_per_iter=round(per, 3), iters_per_epoch=iters,
                                      train_min_per_epoch=round(per * iters / 60, 1), val_min_per_epoch=round(vmin, 1),
                                      gpu_mem_gb=round(torch.cuda.max_memory_allocated(dev) / 1e9, 2))))
                return
        wt, tc, et = validate(model, val_cache, dev)
        hist.append(dict(epoch=ep, train_loss=tl / max(n, 1), val_wt=wt, val_tc=tc, val_et=et,
                         lr=opt.param_groups[0]["lr"], minutes=(time.time() - t0) / 60))
        if wt > best:
            best, bad = wt, 0; torch.save(model.state_dict(), f"{run}/best.pth")
        else:
            bad += 1
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(),
                        sched=sched.state_dict(), epoch=ep, best=best, bad=bad, hist=hist), f"{run}/last.pth")
        pd.DataFrame(hist).to_csv(f"{run}/history.csv", index=False)
        print(f"[{a.arch} s{a.seed}] epoch {ep}/{a.max_epochs} loss {tl / max(n, 1):.4f} | val WT {wt:.4f} TC {tc:.4f} "
              f"ET {et:.4f} | best {best:.4f} | {hist[-1]['minutes']:.1f} min", flush=True)
        if ep >= a.min_epochs and bad >= a.patience: break
    json.dump(dict(best_val_wt=best, best_epoch=int(max(hist, key=lambda h: h["val_wt"])["epoch"]),
                   epochs_run=len(hist)), open(f"{run}/done.json", "w"), indent=2)
    print("finished", run, "best val WT", round(best, 4))

if __name__ == "__main__":
    main()
