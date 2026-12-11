"""Show what XGBoost does with a ranking objective when no query groups are given.

Trains rank:pairwise for a few rounds three ways on the first rows of a converted training split and compares the
predictions: (a) no group info (as in the original xgb.py), (b) one explicit group spanning all rows, (c) the real
per-query groups. (a) == (b) exactly means XGBoost treated the whole dataset as a single query.

    python discriminative/check_xgb_groups.py data/MSLR-WEB10K/by_fraction/Fold1/k1.0
"""
import sys

import numpy as np
import xgboost as xgb

data_dir = sys.argv[1]
n = 200_000
X = np.load(f"{data_dir}/X_train.npy")[:n]
y = np.load(f"{data_dir}/y_train.npy")[:n]
q = np.load(f"{data_dir}/idx_train.npy")[:n]
params = dict(objective="rank:pairwise", tree_method="hist", max_depth=6, seed=42,
              lambdarank_num_pair_per_sample=10, lambdarank_pair_method="topk")


def fit(dm):
    return xgb.train(params, dm, 20).predict(xgb.DMatrix(X))


no_group = fit(xgb.DMatrix(X, label=y))
one = xgb.DMatrix(X, label=y)
one.set_group([len(y)])
one_group = fit(one)
starts = np.concatenate([[0], np.flatnonzero(np.diff(q)) + 1])
real = xgb.DMatrix(X, label=y)
real.set_group(np.diff(np.concatenate([starts, [len(q)]])))
real_groups = fit(real)
print("xgboost", xgb.__version__, "| queries in sample:", len(starts))
print("no groups == one group spanning all rows:", np.array_equal(no_group, one_group),
      "max |diff| =", float(np.abs(no_group - one_group).max()))
print("no groups == real query groups:          ", np.array_equal(no_group, real_groups),
      "max |diff| =", float(np.abs(no_group - real_groups).max()))
