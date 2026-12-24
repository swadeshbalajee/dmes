"""Offline fitting for baselines/ablations that are not trained by LM-loss SGD through the receiver.

python -m dmes.fit_offline static_deltas            # A3: mean (expert - ref) deltas per layer, router-train tokens
python -m dmes.fit_offline expertsteer              # B10: RFM steering vectors + Gaussian-MI layer-pair selection
python -m dmes.fit_offline finesteer --seed 42      # B11: MoSE prototypes + residual basis + regression
python -m dmes.fit_offline prompt_router --seed 42  # B17: prompt router trained on mixture likelihood
All data: router-train split only (1,500 = 500/domain). FinQA never used.
"""
import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from .common import balanced_effective_batches, collate_right, linear_warmup_decay, load_split, set_seed, tokenize_example
from .engine import Stream, load_stack, run_receiver, run_source_pass
from .methods.dmes import EXPERTS, rmsnorm
from .paths import RUNS, SMALL, snapshot
from .registry import expert_dir

DOMS = ("math", "code", "med")


def setup():
    tok = AutoTokenizer.from_pretrained(snapshot(SMALL))
    stack = load_stack(SMALL)
    for d in DOMS:
        stack.load_peft_adapter(d, expert_dir(d))
    recs = [r for d in DOMS for r in load_split(f"{d}_router_train")]
    exs = [tokenize_example(tok, r) for r in recs]
    return tok, stack, recs, exs


def batches(exs, bs, tok, dev="cuda"):
    for j in range(0, len(exs), bs):
        yield j, collate_right(exs[j:j + bs], tok.eos_token_id, dev)


# ---------------------------------------------------------------------------------------------------------
@torch.no_grad()
def static_deltas(a):
    tok, stack, recs, exs = setup()
    layers = sorted({5, 6, 7, 12, 13, 14, 19, 20, 21})
    st = [Stream("ref", None, max(layers) + 1)] + [Stream(e, e, max(layers) + 1) for e in EXPERTS]
    acc = {l: torch.zeros(3, stack.d, dtype=torch.float64, device="cuda") for l in layers}
    n = 0
    for j, b in batches(exs, 8, tok):
        out = run_source_pass(stack, st, input_ids=b["input_ids"], pos=b["pos"], key_valid=b["valid"], keep_layers=layers)
        v = b["valid"]
        for l in layers:
            for i, e in enumerate(EXPERTS):
                acc[l][i] += (out[(e, l)] - out[("ref", l)]).double()[v].sum(0)
        n += int(v.sum())
    res = {l: (acc[l] / n).float().cpu() for l in layers}
    torch.save(res, RUNS / "static_deltas.pt")
    print({l: [float(x.norm()) for x in res[l]] for l in layers})


# ---------------------------------------------------------------------------------------------------------
def rfm_direction(X, y, iters=5, reg=1e-3):
    """Recursive Feature Machine (Laplace kernel with learned Mahalanobis metric M, AGOP update).
    X [n,d] standardised fp32 cuda, y [n] {0,1}. Returns top eigenvector of final M (unit norm) and M."""
    n, d = X.shape
    M = torch.eye(d, device=X.device)
    yy = (y.float() - y.float().mean())[:, None]
    for t in range(iters):
        XM = X @ M
        sq = (XM * X).sum(1)
        D2 = (sq[:, None] + sq[None] - 2 * XM @ X.T).clamp(min=0)
        D = D2.sqrt()
        L = D[D > 0].median()                                   # bandwidth: median M-distance (our choice)
        K = torch.exp(-D / L)
        alpha = torch.linalg.solve(K + reg * n * torch.eye(n, device=X.device), yy)  # [n,1]
        # grad_x f(x_j) = sum_i alpha_i K_ij * (-1/L) * M (x_j - x_i) / D_ij
        W = alpha[:, 0][:, None] * K / D.clamp(min=1e-8) * (D > 0)          # [i,j]
        G = -(1.0 / L) * ((W.sum(0)[:, None] * X) - W.T @ X) @ M            # [n_j, d]
        M = G.T @ G / n
        M = M / M.diagonal().mean().clamp(min=1e-12)
    ev, U = torch.linalg.eigh(M)
    return U[:, -1], M


def gaussian_mi(A, B, k=16):
    """Gaussian MI between two sets of vectors (n x d each): PCA(k) per side, CCA correlations,
    I = -1/2 sum log(1 - rho^2). (ExpertSteer cites Zhelezniak et al. 2020; estimator not specified -> our choice.)"""
    def pca(Z):
        Z = Z - Z.mean(0)
        U, S, V = torch.linalg.svd(Z, full_matrices=False)
        return Z @ V[:k].T
    a, b = pca(A.double()), pca(B.double())
    n = a.shape[0]
    Saa, Sbb, Sab = a.T @ a / n, b.T @ b / n, a.T @ b / n
    ia = torch.linalg.inv(torch.linalg.cholesky(Saa + 1e-6 * torch.eye(k, device=a.device, dtype=a.dtype)))
    ib = torch.linalg.inv(torch.linalg.cholesky(Sbb + 1e-6 * torch.eye(k, device=a.device, dtype=a.dtype)))
    rho = torch.linalg.svdvals(ia @ Sab @ ib.T).clamp(max=0.999)
    return float(-0.5 * torch.log(1 - rho ** 2).sum())


@torch.no_grad()
def expertsteer(a):
    tok, stack, recs, exs = setup()
    L = stack.L
    pexs = [tokenize_example(tok, r, with_completion=False) for r in recs]
    doms = np.array([r["domain"] for r in recs])
    feats = {n: torch.zeros(len(pexs), L, stack.d) for n in ("base",) + EXPERTS}
    st = [Stream("base", None, L)] + [Stream(e, e, L) for e in EXPERTS]
    for j, b in batches(pexs, 16, tok):
        out = run_source_pass(stack, st, input_ids=b["input_ids"], pos=b["pos"], key_valid=b["valid"],
                              keep_layers=range(L))
        last = b["valid"].sum(1) - 1
        for n in feats:
            for l in range(L):
                feats[n][j:j + len(last), l] = out[(n, l)][torch.arange(len(last)), last].float().cpu()
    result, info = {}, {}
    t0 = time.time()
    for e in EXPERTS:
        pos_idx = np.where(doms == e)[0]
        y = torch.tensor(doms == e, device="cuda")
        vecs = {}
        for i in range(L):
            X = feats[e][:, i].cuda()
            mu, sd = X.mean(0), X.std(0).clamp(min=1e-4)
            Z = (X - mu) / sd
            u, _ = rfm_direction(Z, y)
            v = u * sd                                   # back to raw residual coordinates
            v = v / v.norm()
            if (X[y] @ v).mean() < (X[~y] @ v).mean():
                v = -v
            vecs[i] = v.cpu()
        # MI between expert layer i (domain-e prompts) and target base layer j
        mi = np.zeros((L, L))
        for i in range(L):
            A = feats[e][pos_idx, i].cuda()
            for jj in range(L):
                mi[i, jj] = gaussian_mi(A, feats["base"][pos_idx, jj].cuda())
        order = np.dstack(np.unravel_index(np.argsort(mi, axis=None), mi.shape))[0]
        result[e] = [(int(i), int(jj), vecs[int(i)]) for i, jj in order[:10]]   # lowest-MI first
        info[e] = {"pairs": [(int(i), int(jj), float(mi[i, jj])) for i, jj in order[:10]], "mi": mi.tolist()}
        print(e, info[e]["pairs"][:5], f"{time.time() - t0:.0f}s", flush=True)
    (RUNS / "expertsteer").mkdir(parents=True, exist_ok=True)
    torch.save(result, RUNS / "expertsteer" / "vectors.pt")
    json.dump(info, open(RUNS / "expertsteer" / "selection.json", "w"))


# ---------------------------------------------------------------------------------------------------------
@torch.no_grad()
def finesteer_features(layer=12):
    tok, stack, recs, exs = setup()
    hq, delta = [], []
    for j, b in batches(exs, 8, tok):
        out = run_source_pass(stack, [Stream("ref", None, layer + 1)] + [Stream(e, e, layer + 1) for e in EXPERTS],
                              input_ids=b["input_ids"], pos=b["pos"], key_valid=b["valid"], keep_layers=[layer])
        npr = (b["valid"] & ~b["labels_mask"]).sum(1)
        for r in range(len(npr)):
            d = b["domains"][r]
            hq.append(out[("ref", layer)][r, npr[r] - 1].float().cpu())
            m = b["labels_mask"][r]
            delta.append((out[(d, layer)][r][m].float() - out[("ref", layer)][r][m].float()).mean(0).cpu())
    return torch.stack(hq), torch.stack(delta)


def finesteer(a):
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.metrics import calinski_harabasz_score
    from .methods.baselines import MoSE
    cache = RUNS / "finesteer" / "features.pt"
    cache.parent.mkdir(parents=True, exist_ok=True)
    if not cache.exists():
        hq, delta = finesteer_features(12)
        torch.save({"hq": hq, "delta": delta}, cache)
    z = torch.load(cache)
    hq, delta = z["hq"], z["delta"]
    set_seed(a.seed)
    # prototypes (official MoSE preset): normalised deltas, PCA(256) for clustering, K in [4,10] by Calinski
    nd = F.normalize(delta, dim=-1).numpy()
    work = PCA(n_components=min(256, len(nd) - 1), random_state=a.seed).fit_transform(nd)
    best = max(range(4, 11), key=lambda k: calinski_harabasz_score(
        work, KMeans(n_clusters=k, random_state=42, n_init=10, max_iter=300).fit_predict(work)))
    lab = KMeans(n_clusters=best, random_state=42, n_init=20, max_iter=500).fit_predict(work)
    C = torch.stack([torch.tensor(nd[lab == i]).mean(0) for i in range(best)])
    U = torch.tensor(PCA(n_components=10, random_state=a.seed).fit(
        (delta - delta.mean(0)).numpy()).components_.T).float()
    fm, fs = torch.zeros(hq.shape[1]), torch.ones(hq.shape[1])      # official code: raw h_q (no standardisation)
    if a.standardize:
        fm, fs = hq.mean(0), hq.std(0).clamp(min=1e-4)
    X = ((hq - fm) / fs).cuda()
    Y = delta.cuda()
    g = torch.Generator().manual_seed(a.seed)
    perm = torch.randperm(len(X), generator=g)
    nv = round(0.1 * len(X))
    va, tr = perm[:nv], perm[nv:]
    mose = MoSE(C, U).cuda()
    opt = torch.optim.AdamW(mose.parameters(), lr=5e-4, weight_decay=1e-5)
    best_v, best_state, bad = float("inf"), None, 0
    base_mse = float(F.mse_loss(Y[tr].mean(0).expand_as(Y[va]), Y[va]))
    for ep in range(100):
        opt.zero_grad()
        loss = F.mse_loss(mose(X[tr]), Y[tr])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mose.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            v = float(F.mse_loss(mose(X[va]), Y[va]))
        if v < best_v:
            best_v, best_state, bad = v, {k: x.detach().clone() for k, x in mose.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 8:
                break
    print(f"FineSteer K={best} epochs={ep + 1} val_mse={best_v:.4f} (predict-mean baseline {base_mse:.4f})")
    torch.save({"C": C, "U": U, "state": best_state, "layer": 12, "fm": fm, "fs": fs, "K": best,
                "val_mse": best_v, "mean_baseline_mse": base_mse, "epochs": ep + 1},
               RUNS / "finesteer" / f"mose_s{a.seed}.pt")


# ---------------------------------------------------------------------------------------------------------
@torch.no_grad()
def prompt_router_data():
    tok, stack, recs, exs = setup()
    feats, ll = [], []
    for j, b in batches(exs, 8, tok):
        npr = (b["valid"] & ~b["labels_mask"]).sum(1)
        Pm = int(npr.max())
        pkv = torch.arange(Pm, device="cuda")[None] < npr[:, None]
        h = rmsnorm(stack.final_norm(run_receiver(stack, None, input_ids=b["input_ids"][:, :Pm],
                                                   pos=b["pos"][:, :Pm], key_valid=pkv)))
        m = pkv.float()[..., None]
        feats.append(((h * m).sum(1) / m.sum(1)).cpu())
        out = run_source_pass(stack, [Stream(e, e, stack.L) for e in EXPERTS], input_ids=b["input_ids"], pos=b["pos"],
                              key_valid=b["valid"], want_final=True)
        lm = b["labels_mask"][:, 1:]
        tgt = b["input_ids"][:, 1:]
        cols = []
        for e in EXPERTS:
            lp = F.log_softmax(stack.logits(out[(e, "final")][:, :-1]).float(), -1)
            tok_lp = lp.gather(-1, tgt[..., None])[..., 0] * lm
            cols.append(tok_lp.sum(1))
        ll.append(torch.stack(cols, 1).cpu())
    return torch.cat(feats), torch.cat(ll), [e["domain"] for e in exs]


def prompt_router(a):
    from .methods.baselines import PromptRouter
    cache = RUNS / "prompt_router_data.pt"
    if not cache.exists():
        f, ll, doms = prompt_router_data()
        torch.save({"f": f, "ll": ll, "doms": doms}, cache)
    z = torch.load(cache)
    f, ll, doms = z["f"].cuda(), z["ll"].cuda(), z["doms"]
    set_seed(a.seed)
    net = torch.nn.Sequential(torch.nn.Linear(f.shape[1], 128), torch.nn.SiLU(), torch.nn.Linear(128, 3)).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.01)
    exs = [{"i": i, "domain": d} for i, d in enumerate(doms)]
    bat = balanced_effective_batches(exs, 16, a.seed, 2)
    warm = max(1, round(0.03 * len(bat)))
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: linear_warmup_decay(s, len(bat), warm))
    log = []
    for s, eb in enumerate(bat):
        idx = torch.tensor([e["i"] for e in eb], device="cuda")
        loss = -torch.logsumexp(net(f[idx]).log_softmax(-1) + ll[idx], -1).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sch.step()
        log.append({"step": s + 1, "loss": float(loss)})
    with torch.no_grad():
        choice = net(f).argmax(-1).cpu().numpy()
    best = ll.argmax(-1).cpu().numpy()
    print("train agreement with argmax-likelihood expert:", float((choice == best).mean()),
          "choice by domain:", {d: np.bincount(choice[np.array(doms) == d], minlength=3).tolist() for d in DOMS})
    out = RUNS / "train" / f"B17_prompt_router_s{a.seed}"
    out.mkdir(parents=True, exist_ok=True)
    torch.save({f"net.{k}": v.cpu() for k, v in net.state_dict().items()}, out / "method.pt")
    with open(out / "train_log.jsonl", "w") as fh:
        for r in log:
            fh.write(json.dumps(r) + "\n")
    (out / "DONE").touch()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--standardize", action="store_true")
    a = ap.parse_args()
    {"static_deltas": static_deltas, "expertsteer": expertsteer, "finesteer": finesteer,
     "prompt_router": prompt_router}[a.what](a)
