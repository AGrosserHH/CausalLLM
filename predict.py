"""
Run the trained model on your own CSV: causal graph + treatment effect in one go.

  python predict.py --ckpt runs/base/final.pt --csv mydata.csv --treatment smoker --outcome blood_pressure
  python predict.py --ckpt runs/base/final.pt --csv mydata.csv                # discovery only
  python predict.py ... --columns age,bmi,smoker,blood_pressure                 # choose columns (max 30)

Writes <out>/edges.csv (source, target, probability) and, with --treatment/--outcome,
<out>/cate.csv (estimated effect per row). Treatment must be coded 0/1; other columns numeric.
For a valid TOTAL effect, give only covariates measured before the treatment (no mediators).
"""
import argparse
import os

import numpy as np
import pandas as pd

from infer import COVARIATE, OUTCOME, TREATMENT, load_model, predict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--treatment")
    ap.add_argument("--outcome")
    ap.add_argument("--columns", help="comma-separated subset of columns (default: all numeric)")
    ap.add_argument("--ensemble", type=int, default=8)
    ap.add_argument("--min-prob", type=float, default=0.3, help="only list edges above this probability")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    if bool(a.treatment) != bool(a.outcome):
        raise SystemExit("Give both --treatment and --outcome, or neither (discovery only).")

    df = pd.read_csv(a.csv)
    cols = a.columns.split(",") if a.columns else list(df.select_dtypes("number").columns)
    for c in [a.treatment, a.outcome]:
        if c and c not in cols:
            cols.append(c)
    df = df[cols].dropna()
    print(f"{len(df)} rows x {len(cols)} columns")

    roles = [COVARIATE] * len(cols)
    if a.treatment:
        t = df[a.treatment].to_numpy()
        if not set(np.unique(t)) <= {0, 1}:
            raise SystemExit(f"Treatment '{a.treatment}' must be coded 0/1.")
        roles[cols.index(a.treatment)] = TREATMENT
        roles[cols.index(a.outcome)] = OUTCOME

    model = load_model(a.ckpt)
    X = df.to_numpy(dtype=np.float32)
    qry = None
    if a.treatment:
        ti = cols.index(a.treatment)
        q1, q0 = X.copy(), X.copy()
        q1[:, ti], q0[:, ti] = 1.0, 0.0
        qry = np.vstack([q1, q0])
    edge_prob, yq = predict(model, X, roles, qry, n_ensemble=a.ensemble)

    os.makedirs(a.out, exist_ok=True)
    edges = [(cols[i], cols[j], edge_prob[i, j]) for i in range(len(cols)) for j in range(len(cols))
             if i != j and edge_prob[i, j] >= a.min_prob]
    edges.sort(key=lambda e: -e[2])
    pd.DataFrame(edges, columns=["source", "target", "probability"]).to_csv(f"{a.out}/edges.csv", index=False)
    print(f"\nLikely causal edges (P >= {a.min_prob}):")
    for s, t_, p in edges[:30]:
        print(f"  {s} -> {t_}: {p:.2f}")

    if a.treatment:
        n = len(X)
        cate = yq[:n] - yq[n:]
        pd.DataFrame({"row": df.index, "cate": cate}).to_csv(f"{a.out}/cate.csv", index=False)
        print(f"\nEstimated average effect of {a.treatment}=1 vs 0 on {a.outcome}: {cate.mean():.4g}")
        print(f"CATE spread across rows: 10th pct {np.percentile(cate, 10):.4g}, "
              f"median {np.median(cate):.4g}, 90th pct {np.percentile(cate, 90):.4g}")
    print(f"\nSaved to {a.out}/")


if __name__ == "__main__":
    main()
