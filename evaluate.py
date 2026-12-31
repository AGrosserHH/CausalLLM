"""
Evaluate a trained CausalFM.

  python evaluate.py synthetic --ckpt runs/base/final.pt     # held-out synthetic SCMs + baselines
  python evaluate.py ihdp      --ckpt runs/base/final.pt     # effect estimation (PEHE, ATE error)
  python evaluate.py sachs     --ckpt runs/base/final.pt --pc   # discovery on real protein data
"""
import argparse
import glob
import os
import re

import numpy as np
import torch

import metrics as M
from infer import estimate_effects, load_model, predict
from model import forward_batch
from prior import PriorConfig, sample_batch

SACHS_VARS = ["Raf", "Mek", "Plcg", "PIP2", "PIP3", "Erk", "Akt", "PKA", "PKC", "P38", "Jnk"]
# 17-edge consensus network (as in the bnlearn "sachs" network)
SACHS_EDGES = [("Erk", "Akt"), ("PKA", "Akt"), ("Mek", "Erk"), ("PKA", "Erk"), ("PKA", "Jnk"),
               ("PKC", "Jnk"), ("PKA", "Mek"), ("PKC", "Mek"), ("Raf", "Mek"), ("PKA", "P38"),
               ("PKC", "P38"), ("PIP3", "PIP2"), ("Plcg", "PIP2"), ("Plcg", "PIP3"), ("PKC", "PKA"),
               ("PKA", "Raf"), ("PKC", "Raf")]
SACHS_ALIASES = {"raf": "Raf", "praf": "Raf", "mek": "Mek", "pmek": "Mek", "plcg": "Plcg", "plc": "Plcg",
                 "pip2": "PIP2", "pip3": "PIP3", "erk": "Erk", "p44/42": "Erk",
                 "akt": "Akt", "pakts473": "Akt", "pka": "PKA", "pkc": "PKC", "p38": "P38",
                 "jnk": "Jnk", "pjnk": "Jnk"}


def graph_report(prob, true, label=""):
    off = ~np.eye(len(true), dtype=bool)
    k = int(true.sum())
    g05, gk = M.to_graph(prob, 0.5), M.top_k_graph(prob, k)
    f1, p, r = M.directed_f1(g05, true)
    f1k, _, _ = M.directed_f1(gk, true)
    print(f"{label}AUROC {M.auroc(prob[off], true[off]):.3f} | @0.5: {int(g05.sum())} edges, SHD {M.shd(g05, true)}, "
          f"F1 {f1:.3f} (P {p:.2f} R {r:.2f}) | top-{k}: SHD {M.shd(gk, true)}, F1 {f1k:.3f}")


# ----------------------------------------------------------------------------- synthetic
def eval_synthetic(model, a):
    pcfg = PriorConfig(max_features=model.cfg.max_features)
    dev = next(model.parameters()).device
    torch.manual_seed(a.seed)
    res = {k: [] for k in ["pehe", "pehe_ols", "ate", "ate_dim", "ate_ols", "auroc", "shd", "shd_empty"]}
    gen = torch.Generator(device=dev).manual_seed(0)
    for _ in range(a.batches):
        b = sample_batch(pcfg, a.batch_size, a.n_ctx, a.n_units, dev)
        with torch.no_grad():
            edge_logits, y_logits, y_mu, y_sd = forward_batch(model, b, gen)
        y_hat = (model.bin_mean(y_logits) * y_sd[:, None] + y_mu[:, None]).cpu().numpy()
        prob = torch.sigmoid(edge_logits).cpu().numpy()
        U = a.n_units
        for i in range(a.batch_size):
            fm = b["feat_mask"][i].cpu().numpy()
            d = int(fm.sum())
            true = b["adj"][i, :d, :d].cpu().numpy()
            p = prob[i, :d, :d]
            off = ~np.eye(d, dtype=bool)
            if 0 < true[off].sum() < off.sum():
                res["auroc"].append(M.auroc(p[off], true[off]))
            res["shd"].append(M.shd(M.to_graph(p), true))
            res["shd_empty"].append(M.shd(np.zeros_like(true), true))
            if not bool(b["has_effect"][i]):
                continue
            roles = b["roles"][i, :d].cpu().numpy()
            ctx, qry = b["ctx"][i, :, :d].cpu().numpy(), b["qry"][i, :, :d].cpu().numpy()
            tc, yc, cov = int(np.where(roles == 1)[0][0]), int(np.where(roles == 2)[0][0]), roles == 0
            tau = b["tau"][i].cpu().numpy()
            tau_hat = y_hat[i, :U] - y_hat[i, U:]
            tau_ols = M.ols_t_learner(ctx[:, cov], ctx[:, tc], ctx[:, yc], qry[:U, cov], qry[U:, cov])
            res["pehe"].append(M.pehe(tau_hat, tau))
            res["pehe_ols"].append(M.pehe(tau_ols, tau))
            res["ate"].append(abs(tau_hat.mean() - tau.mean()))
            res["ate_ols"].append(abs(tau_ols.mean() - tau.mean()))
            res["ate_dim"].append(abs(M.diff_in_means(ctx[:, tc], ctx[:, yc]) - tau.mean()))
    m = {k: float(np.mean(v)) for k, v in res.items()}
    print(f"Synthetic ({a.batches * a.batch_size} datasets, {a.n_ctx} rows; outcome sd = 1)")
    print(f"  Discovery  AUROC {m['auroc']:.3f} | SHD {m['shd']:.2f} (empty graph: {m['shd_empty']:.2f})")
    print(f"  Effects    PEHE  {m['pehe']:.3f} (linear T-learner: {m['pehe_ols']:.3f})")
    print(f"             |ATE error| {m['ate']:.3f} (diff-in-means: {m['ate_dim']:.3f}, linear: {m['ate_ols']:.3f})")


# ----------------------------------------------------------------------------- IHDP
def eval_ihdp(model, a):
    files = sorted(glob.glob(os.path.join(a.data, "ihdp_npci_*.csv")),
                   key=lambda f: int(re.findall(r"(\d+)\.csv", f)[0]))
    if not files:
        raise SystemExit(f"No IHDP files in {a.data}; run download_benchmarks.py")
    rows = []
    for f in files:
        d = np.loadtxt(f, delimiter=",")
        t, yf, mu0, mu1, x = d[:, 0], d[:, 1], d[:, 3], d[:, 4], d[:, 5:]
        tau = mu1 - mu0
        cate, ate, edges = estimate_effects(model, x, t, yf, n_ensemble=a.ensemble)
        cate_ols = M.ols_t_learner(x, t, yf, x, x)
        rows.append([M.pehe(cate, tau), abs(ate - tau.mean()),
                     M.pehe(cate_ols, tau), abs(cate_ols.mean() - tau.mean()),
                     abs(M.diff_in_means(t, yf) - tau.mean())])
        print(f"{os.path.basename(f)}: PEHE {rows[-1][0]:.3f} | |ATE err| {rows[-1][1]:.3f} "
              f"(true ATE {tau.mean():.2f}, estimated {ate:.2f})")
    r = np.array(rows)
    se = r.std(0) / np.sqrt(len(r))
    print(f"\nIHDP in-sample, {len(r)} replications (mean ± s.e.)")
    print(f"  CausalFM          PEHE {r[:, 0].mean():.3f} ± {se[0]:.3f} | |ATE err| {r[:, 1].mean():.3f} ± {se[1]:.3f}")
    print(f"  linear T-learner  PEHE {r[:, 2].mean():.3f} ± {se[2]:.3f} | |ATE err| {r[:, 3].mean():.3f} ± {se[3]:.3f}")
    print(f"  diff-in-means                     | |ATE err| {r[:, 4].mean():.3f} ± {se[4]:.3f}")
    names = [f"x{i + 1}" for i in range(x.shape[1])] + ["T", "Y"]
    top = np.argsort(edges[:, -1])[::-1][:5]
    print("  most likely direct causes of Y (last replication):",
          ", ".join(f"{names[i]} ({edges[i, -1]:.2f})" for i in top))


# ----------------------------------------------------------------------------- Sachs
def load_sachs(path):
    with open(path) as fh:
        header = [h.strip('"\'') for h in fh.readline().split()]
    data = np.loadtxt(path, skiprows=1)
    names = [SACHS_ALIASES.get(h.lower(), h) for h in header]
    missing = set(SACHS_VARS) - set(names)
    if missing:
        raise SystemExit(f"Unexpected Sachs header {header}; missing {missing}")
    return data[:, [names.index(v) for v in SACHS_VARS]]


def eval_sachs(model, a):
    path = os.path.join(a.data, "sachs.data.txt")
    data = load_sachs(path)
    if a.log:
        data = np.log1p(np.clip(data, 0, None))
    true = np.zeros((11, 11), dtype=int)
    for s, t in SACHS_EDGES:
        true[SACHS_VARS.index(s), SACHS_VARS.index(t)] = 1
    prob, _ = predict(model, data, [0] * 11, n_ensemble=a.ensemble)
    print(f"Sachs ({len(data)} cells, 11 proteins, {true.sum()} reference edges)")
    graph_report(prob, true, "  CausalFM  ")
    order = np.dstack(np.unravel_index(np.argsort(prob, axis=None)[::-1], prob.shape))[0][:20]
    print("  top 20 predicted edges (* = in reference, r = reversed):")
    for i, j in order:
        mark = "*" if true[i, j] else ("r" if true[j, i] else " ")
        print(f"   {mark} {SACHS_VARS[i]:>5} -> {SACHS_VARS[j]:<5} {prob[i, j]:.2f}")
    if a.pc:
        try:
            from causallearn.search.ConstraintBased.PC import pc
        except ImportError:
            print("  (pip install causal-learn for the PC baseline)")
            return
        try:
            G = pc(data, 0.05, "fisherz", show_progress=False).G.graph
        except TypeError:                                   # older causal-learn versions
            G = pc(data, 0.05, "fisherz").G.graph
        g = np.zeros((11, 11), dtype=int)
        for i in range(11):
            for j in range(11):
                if G[j, i] == 1 and G[i, j] == -1:       # i -> j
                    g[i, j] = 1
                elif i != j and G[i, j] == -1 and G[j, i] == -1:   # undirected: count both directions
                    g[i, j] = 1
        f1, p, r = M.directed_f1(g, true)
        print(f"  PC (alpha 0.05, Fisher-z): SHD {M.shd(g, true)}, F1 {f1:.3f} (P {p:.2f} R {r:.2f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["synthetic", "ihdp", "sachs"])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", default=None, help="default: data/ihdp or data/sachs")
    ap.add_argument("--ensemble", type=int, default=8)
    ap.add_argument("--batches", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--n-ctx", type=int, default=500)
    ap.add_argument("--n-units", type=int, default=128)
    ap.add_argument("--no-log", dest="log", action="store_false", help="Sachs: skip log transform")
    ap.add_argument("--pc", action="store_true", help="Sachs: also run the PC algorithm (causal-learn)")
    ap.add_argument("--seed", type=int, default=777)
    a = ap.parse_args()
    a.data = a.data or f"data/{a.task}"
    model = load_model(a.ckpt)
    {"synthetic": eval_synthetic, "ihdp": eval_ihdp, "sachs": eval_sachs}[a.task](model, a)


if __name__ == "__main__":
    main()
