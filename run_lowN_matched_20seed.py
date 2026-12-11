# -*- coding: utf-8 -*-
"""Standalone Reproducible 20-Seed Few-Shot Learning Curves & Matched Paired Baselines
on PG20 (20 enzymes) and PG30 (30 enzymes) directly from staged Tier-2 per-variant predictor scores.

Reproduces the exact baseline 13 arms + default train100 anchor on identical outer splits (seeds 1001..1020,
budgets N in {10, 20, 30, 50, 100, 200}) and adds the matched low-dimensional baselines requested in
Major Comment 2:
 - S3_Uniform5Fam   : zero-label uniform average of the exact same 5 family features (X_fA1)
 - OrdinaryRidge_5fam : L2 Ridge using ONLY the exact same 5 family features (inner 5-fold pos-CV tuned)
 - S2b         : frozen zero-label 14-route equal z-average (already matched)

Outputs:
 - pg20_pg30_train100_15arms.json / .tsv
 - pg20_pg30_fewshot_20seed_15arms_summary.tsv
 - pg20_pg30_fewshot_20seed_15arms_paired_contrasts.tsv / .json
 - pg20_pg30_fewshot_20seed_15arms_per_enzyme_per_seed.tsv.gz (3,600 enzyme x N x seed rows)

Zero hardcoded workstation paths; accepts --tier2-root and --out-dir CLI arguments.
"""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True

import argparse
import csv
import json
import math
import os
import re
import time
import zlib
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
  os.environ[_k] = "2"

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon

CA_TAG = {
  "ANCSZ_Hobbs_2022": "ANCSZ",
  "CASP3_HUMAN_Roychowdhury_2020": "CASP3",
  "CP2C9_HUMAN_Amorosi_2021_activity": "CP2C9",
  "ESTA_BACSU_Nutschel_2020": "LipaseA",
  "HSP82_YEAST_Flynn_2019": "HSP82",
  "MTHR_HUMAN_Weile_2021": "MTHR",
  "Q59976_STRSQ_Romero_2015": "Bgl3",
  "RNC_ECOLI_Weeks_2023": "RNC",
  "SERC_HUMAN_Xie_2023": "SERC",
  "VKOR1_HUMAN_Chiasson_2020_activity": "VKOR1",
}
CL10_ASSAYS = sorted(CA_TAG.keys())

SIGN = {
  "esm_zeroshot_esm2": 1.0, "esm_zeroshot_esm1v": 1.0, "esm_zeroshot_esm1b": 1.0,
  "esmc_zeroshot": 1.0, "esm3_zeroshot": 1.0,
  "tranception": 1.0, "tranception_retrieval": 1.0, "gemme": 1.0,
  "protssn": 1.0, "saprot": 1.0,
  "thermompnn": -1.0, "thermompnn_d": -1.0, "rasp": -1.0, "janusddg": 1.0,
}
MAINCOL = {
  "esm_zeroshot_esm2": "esm_indep_sum", "esm_zeroshot_esm1v": "esm_indep_sum",
  "esm_zeroshot_esm1b": "esm_indep_sum", "esmc_zeroshot": "esmc_indep_sum",
  "esm3_zeroshot": "esm3_indep_sum", "tranception": "tranception_score",
  "tranception_retrieval": "tranception_score", "gemme": "gemme_norm_pred",
  "protssn": "protssn_score", "saprot": "saprot_score",
  "thermompnn": "ddg_additive_sum", "thermompnn_d": "ddg_additive_sum",
  "rasp": "rasp_ddg", "janusddg": "janusddg_ddg",
}
LAM_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
BETA_GRID = (0.0, 0.05, 0.15, 0.30)
HSU_ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)
RIDGE_ALPHAS = (1.0, 3.0, 10.0, 100.0)
AA20 = "ACDEFGHIKLMNPQRSTVWY"
AAIDX = {a: i for i, a in enumerate(AA20)}

BUDGETS = (10, 20, 30, 50, 100, 200)
SEEDS_20 = list(range(1001, 1021))
NBOOT = 10000
SEED = 20261122

ARMS_15 = [
  "A1",
  "ActChip-Pure4Fam",
  "Kish-LCB",
  "S3_Uniform5Fam",
  "OrdinaryRidge_5fam",
  "Hsu_AugRidge_5fam",
  "Hsu_AugRidge_ESM2",
  "PL_RankNet_5fam",
  "PL_RankNet_ESM2",
  "ERA_5fam",
  "ESM2-Ridge",
  "BestRoute",
  "BestFamily",
  "S2b",
  "S1_ESM2",
]


def zscore(v: np.ndarray) -> np.ndarray:
  v = np.asarray(v, dtype=np.float64)
  sd = float(v.std())
  return (v - float(v.mean())) / (sd if sd > 1e-15 else 1.0)


def spearman(x: np.ndarray, y: np.ndarray) -> float:
  a, b = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
  if a.size < 3:
    return float("nan")
  ra = rankdata(a, method="average")
  rb = rankdata(b, method="average")
  ra -= ra.mean()
  rb -= rb.mean()
  da, db = math.sqrt(float(np.dot(ra, ra))), math.sqrt(float(np.dot(rb, rb)))
  return float(np.dot(ra, rb) / (da * db)) if da > 1e-15 and db > 1e-15 else float("nan")


def paired_stats_vec(xs: list[float], ys: list[float], nboot: int = NBOOT, seed: int = SEED) -> dict:
  d = np.asarray(xs, dtype=np.float64) - np.asarray(ys, dtype=np.float64)
  n = d.size
  rng = np.random.default_rng(seed)
  idx = rng.integers(0, n, size=(nboot, n))
  bs = d[idx].mean(axis=1)
  lo, hi = np.percentile(bs, [2.5, 97.5])
  mean_d = float(d.mean())
  nz = d[np.abs(d) > 1e-12]
  wp = float(wilcoxon(nz).pvalue) if nz.size >= 3 else 1.0
  w = int((d > 1e-12).sum())
  l = int((d < -1e-12).sum())
  t = n - w - l
  return {
    "n": int(n),
    "mean_a": round(float(np.mean(xs)), 6),
    "mean_b": round(float(np.mean(ys)), 6),
    "mean_delta": round(mean_d, 6),
    "boot_ci95_lo": round(float(lo), 6),
    "boot_ci95_hi": round(float(hi), 6),
    "wilcoxon_p": round(wp, 6),
    "w_t_l": f"{w}W/{t}T/{l}L" if t else f"{w}W/{l}L",
  }


def boot_ci_mean(vals: list[float], nboot: int = NBOOT, seed: int = SEED) -> list[float]:
  v = np.asarray(vals, dtype=np.float64)
  rng = np.random.default_rng(seed)
  bs = v[rng.integers(0, v.size, size=(nboot, v.size))].mean(axis=1)
  lo, hi = np.percentile(bs, [2.5, 97.5])
  return [round(float(lo), 6), round(float(hi), 6)]


def holm_bonferroni(ps: list[float]) -> list[float]:
  m = len(ps)
  order = sorted(range(m), key=lambda i: ps[i])
  out = [0.0] * m
  cur_max = 0.0
  for rank_i, idx in enumerate(order):
    val = min(1.0, ps[idx] * (m - rank_i))
    cur_max = max(cur_max, val)
    out[idx] = round(cur_max, 6)
  return out


def parse_mut(m: str):
  mm = re.match(r"^([A-Z])(\d+)([A-Z])$", m or "")
  if not mm:
    return None
  return mm.group(1), int(mm.group(2)), mm.group(3)


def parse_csv_col(p: Path, col: str | None) -> dict[str, float]:
  if not p.is_file():
    return {}
  with p.open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
    rd = csv.DictReader(fh)
    if not rd.fieldnames:
      return {}
    use = col if (col and col in rd.fieldnames) else None
    if use is None:
      cand = [c for c in rd.fieldnames if c not in ("candidate", "n_mut", "note", "detail", "score_direction", "unit")]
      use = cand[0] if cand else None
    if use is None:
      return {}
    out = {}
    for r in rd:
      c = (r.get("candidate") or "").strip()
      if not c or c == "WT":
        continue
      try:
        v = float(r[use])
        if math.isfinite(v):
          out[c] = v
      except Exception:
        pass
  return out


def make_pos_folds_local(pos_tr: np.ndarray, k: int = 5) -> list[np.ndarray]:
  uniq = sorted(set(int(p) for p in pos_tr if p >= 0))
  if len(uniq) < 2:
    return []
  k = min(k, len(uniq))
  fmap = {p: i % k for i, p in enumerate(uniq)}
  folds = [[] for _ in range(k)]
  for i, p in enumerate(pos_tr):
    if int(p) >= 0:
      folds[fmap[int(p)]].append(i)
  return [np.array(f, dtype=np.int64) for f in folds if f]


def method_c_vec(rh: np.ndarray, lam: float, w0: np.ndarray | None = None) -> np.ndarray:
  k = rh.size
  if w0 is None:
    w0 = np.full(k, 1.0 / k, dtype=np.float64)
  pos_r2 = np.maximum(rh, 0.0) ** 2
  s = float(pos_r2.sum())
  if s <= 1e-15 or lam <= 0.0:
    return w0.copy()
  return (1.0 - lam) * w0 + lam * (pos_r2 / s)


def col_spearmans(X: np.ndarray, y: np.ndarray) -> np.ndarray:
  ry = rankdata(y, method="average")
  ry -= ry.mean()
  dy = math.sqrt(float(np.dot(ry, ry)))
  if dy < 1e-15:
    return np.zeros(X.shape[1], dtype=np.float64)
  out = np.zeros(X.shape[1], dtype=np.float64)
  for j in range(X.shape[1]):
    rx = rankdata(X[:, j], method="average")
    rx -= rx.mean()
    dx = math.sqrt(float(np.dot(rx, rx)))
    out[j] = float(np.dot(rx, ry) / (dx * dy)) if dx > 1e-15 else 0.0
  return out


def ridge_dual_multi_alpha(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, alpha: float) -> np.ndarray:
  mu = Xtr.mean(axis=0)
  sd = Xtr.std(axis=0)
  sd = np.where(sd < 1e-8, 1.0, sd)
  Ztr = (Xtr - mu) / sd
  Zte = (Xte - mu) / sd
  ym = float(ytr.mean())
  yc = ytr - ym
  n, p = Ztr.shape
  if p <= n:
    A = Ztr.T @ Ztr + alpha * np.eye(p, dtype=np.float64)
    w = np.linalg.solve(A, Ztr.T @ yc)
    return Zte @ w + ym
  K = Ztr @ Ztr.T
  a = np.linalg.solve(K + alpha * np.eye(n, dtype=np.float64), yc)
  return (Zte @ (Ztr.T @ a)) + ym


def ordinary_ridge_cv_predict(Xtr: np.ndarray, Xte: np.ndarray, ytr: np.ndarray, folds: list[np.ndarray]) -> np.ndarray:
  """Ordinary L2 Ridge on ONLY the 5 family-level features (in-fold standardization + inner 5-fold pos-CV)."""
  best_a, best_r = HSU_ALPHAS[0], -9.0
  if len(folds) >= 2:
    fold_data = []
    n_tr = ytr.size
    all_idx = np.arange(n_tr)
    for fl in folds:
      mask = np.ones(n_tr, dtype=bool)
      mask[fl] = False
      tr = all_idx[mask]
      te = fl
      if te.size < 2 or tr.size < 4:
        continue
      X_f_tr, X_f_te = Xtr[tr], Xtr[te]
      fmu = X_f_tr.mean(axis=0)
      fsd = np.where(X_f_tr.std(axis=0) < 1e-8, 1.0, X_f_tr.std(axis=0))
      Zf_tr = (X_f_tr - fmu) / fsd
      Zf_te = (X_f_te - fmu) / fsd
      ym = float(ytr[tr].mean())
      yc = ytr[tr] - ym
      fold_data.append((Zf_tr.T @ Zf_tr, Zf_tr.T @ yc, Zf_te, ym, ytr[te]))
    for a in HSU_ALPHAS:
      xs, ys = [], []
      for G, rhs, Zte_f, ym, yte_f in fold_data:
        w = np.linalg.solve(G + a * np.eye(G.shape[0]), rhs)
        pred = Zte_f @ w + ym
        xs.extend(pred.tolist())
        ys.extend(yte_f.tolist())
      if len(xs) >= 5:
        r = spearman(np.array(xs), np.array(ys))
        if math.isfinite(r) and r > best_r:
          best_r, best_a = r, a
  return ridge_dual_multi_alpha(Xtr, ytr, Xte, best_a)


def build_hsu_onehot(pos_tr, wt_tr, aa_tr, pos_te, wt_te, aa_te):
  obs_pairs = set()
  for p, w, a in zip(pos_tr, wt_tr, aa_tr):
    pi, wi, ai = int(p), int(w), int(a)
    if pi >= 0 and wi >= 0:
      obs_pairs.add((pi, wi))
    if pi >= 0 and ai >= 0:
      obs_pairs.add((pi, ai))
  cols = sorted(obs_pairs)
  p_ix = {pair: j for j, pair in enumerate(cols)}
  m = len(cols)
  OH_tr = np.zeros((pos_tr.size, m), dtype=np.float64)
  for i, (p, w, a) in enumerate(zip(pos_tr, wt_tr, aa_tr)):
    pi, wi, ai = int(p), int(w), int(a)
    jw, ja = p_ix.get((pi, wi)), p_ix.get((pi, ai))
    if jw is not None:
      OH_tr[i, jw] -= 1.0
    if ja is not None:
      OH_tr[i, ja] += 1.0
  OH_te = np.zeros((pos_te.size, m), dtype=np.float64)
  for i, (p, w, a) in enumerate(zip(pos_te, wt_te, aa_te)):
    pi, wi, ai = int(p), int(w), int(a)
    jw, ja = p_ix.get((pi, wi)), p_ix.get((pi, ai))
    if jw is not None:
      OH_te[i, jw] -= 1.0
    if ja is not None:
      OH_te[i, ja] += 1.0
  return OH_tr, OH_te


def hsu_aug_ridge_fit_predict(OH_tr, OH_te, Ztr, Zte, ytr, folds):
  mu, sd = Ztr.mean(axis=0), np.where(Ztr.std(axis=0) < 1e-8, 1.0, Ztr.std(axis=0))
  Xtr = np.hstack([OH_tr, (Ztr - mu) / sd])
  Xte = np.hstack([OH_te, (Zte - mu) / sd])
  best_a, best_r = HSU_ALPHAS[0], -9.0
  if len(folds) >= 2:
    fold_data = []
    n_tr = ytr.size
    all_idx = np.arange(n_tr)
    for fl in folds:
      mask = np.ones(n_tr, dtype=bool)
      mask[fl] = False
      tr = all_idx[mask]
      te = fl
      if te.size < 2 or tr.size < 4:
        continue
      X_f_tr, X_f_te = Xtr[tr], Xtr[te]
      fmu = X_f_tr.mean(axis=0)
      fsd = np.where(X_f_tr.std(axis=0) < 1e-8, 1.0, X_f_tr.std(axis=0))
      Zf_tr, Zf_te = (X_f_tr - fmu) / fsd, (X_f_te - fmu) / fsd
      ym = float(ytr[tr].mean())
      yc = ytr[tr] - ym
      nt, p = Zf_tr.shape
      if p <= nt:
        fold_data.append(("primal", Zf_tr.T @ Zf_tr, Zf_tr.T @ yc, Zf_te, ym, ytr[te]))
      else:
        fold_data.append(("dual", Zf_tr @ Zf_tr.T, Zf_te @ Zf_tr.T, yc, ym, ytr[te]))
    for a in HSU_ALPHAS:
      xs, ys = [], []
      for item in fold_data:
        if item[0] == "primal":
          _, G, rhs, Zte_f, ym, yte_f = item
          w = np.linalg.solve(G + a * np.eye(G.shape[0]), rhs)
          pred = Zte_f @ w + ym
        else:
          _, K, Kte, yc, ym, yte_f = item
          coef = np.linalg.solve(K + a * np.eye(K.shape[0]), yc)
          pred = Kte @ coef + ym
        xs.extend(pred.tolist())
        ys.extend(yte_f.tolist())
      if len(xs) >= 5:
        r = spearman(np.array(xs), np.array(ys))
        if math.isfinite(r) and r > best_r:
          best_r, best_a = r, a
  return ridge_dual_multi_alpha(Xtr, ytr, Xte, best_a)


def pl_ranknet_predict(Ztr_s, ytr, Zte_s, lam=1.0, iters=400, lr=0.5):
  n, p = Ztr_s.shape
  w0 = np.zeros(p, dtype=np.float64)
  w = w0.copy()
  rng = np.random.default_rng(20261129)
  order = np.argsort(-ytr, kind="stable")
  n_pairs = min(n * 4, 4000)
  hi_end = max(1, n // 3)
  lo_start = min(n - 1, 2 * n // 3)
  ii = order[rng.integers(0, hi_end, size=n_pairs)]
  jj = order[rng.integers(lo_start, n, size=n_pairs)]
  keep = ytr[ii] > ytr[jj]
  if not np.any(keep):
    return Zte_s @ np.full(p, 1.0 / p)
  diff = Ztr_s[ii[keep]] - Ztr_s[jj[keep]]
  inv_m = 1.0 / float(diff.shape[0])
  for _ in range(iters):
    s = diff @ w
    sig = 1.0 / (1.0 + np.exp(np.clip(s, -30.0, 30.0)))
    g = -(diff.T @ sig) * inv_m + lam * (w - w0)
    w -= lr * g
  return Zte_s @ w


def era_predict(Ztr_s, ytr, Zte_s, rho=1.0):
  n, p = Ztr_s.shape
  w0 = np.zeros(p, dtype=np.float64)
  rng = np.random.default_rng(20261129)
  order = np.argsort(-ytr, kind="stable")
  n_pairs = min(n * 3, 3000)
  mid = max(1, n // 2)
  ii = order[rng.integers(0, mid, size=n_pairs)]
  jj = order[rng.integers(min(n - 1, mid), n, size=n_pairs)]
  keep = ytr[ii] > ytr[jj]
  if not np.any(keep):
    return Zte_s @ np.full(p, 1.0 / p)
  D = Ztr_s[ii[keep]] - Ztr_s[jj[keep]]
  A = D.T @ D + rho * np.eye(p, dtype=np.float64)
  b = D.sum(axis=0) + rho * w0
  w = np.linalg.solve(A, b)
  return Zte_s @ w


def esm2_pos_ridge_predict(pos_tr, esm_tr, ytr, pos_te, esm_te, folds):
  uniq = sorted(set(int(p) for p in pos_tr if p >= 0))
  col = {p: j for j, p in enumerate(uniq)}
  p_dim = len(uniq) + 1
  Xtr = np.zeros((pos_tr.size, p_dim), dtype=np.float64)
  for i, p in enumerate(pos_tr):
    if int(p) >= 0:
      Xtr[i, col[int(p)]] = 1.0
  mu, sd = float(esm_tr.mean()), float(esm_tr.std())
  sd = sd if sd > 1e-12 else 1.0
  Xtr[:, -1] = (esm_tr - mu) / sd
  lam = 3.0
  if len(folds) >= 2:
    best_l, best_r = 3.0, -9.0
    n_tr = ytr.size
    all_idx = np.arange(n_tr)
    f_mats = []
    for fl in folds:
      m = np.ones(n_tr, dtype=bool); m[fl] = False
      tr = all_idx[m]
      A = Xtr[tr]
      f_mats.append((A.T @ A, A.T @ ytr[tr], Xtr[fl], ytr[fl]))
    for l_ in RIDGE_ALPHAS:
      pr, yy = [], []
      for G, rhs, Xf, yf in f_mats:
        coef = np.linalg.solve(G + l_ * np.eye(p_dim), rhs)
        pr.extend((Xf @ coef).tolist())
        yy.extend(yf.tolist())
      if len(pr) >= 5:
        r = spearman(np.array(pr), np.array(yy))
        if math.isfinite(r) and r > best_r + 1e-12:
          best_r, best_l = r, l_
    lam = best_l
  coef = np.linalg.solve(Xtr.T @ Xtr + lam * np.eye(p_dim), Xtr.T @ ytr)
  Xte = np.zeros((pos_te.size, p_dim), dtype=np.float64)
  for i, p in enumerate(pos_te):
    j = col.get(int(p))
    if j is not None:
      Xte[i, j] = 1.0
  Xte[:, -1] = (esm_te - mu) / sd
  return Xte @ coef


def site_dispersed_draw(univ_n: int, pos_u: np.ndarray, N: int, rng) -> np.ndarray:
  by_site = {}
  for i, p in enumerate(pos_u):
    by_site.setdefault(int(p), []).append(i)
  sites = sorted(by_site)
  rng.shuffle(sites)
  for s in sites:
    rng.shuffle(by_site[s])
  picked = []
  depth = 0
  while len(picked) < N:
    for s in sites:
      if depth < len(by_site[s]):
        picked.append(by_site[s][depth])
        if len(picked) >= N:
          break
    depth += 1
  return np.array(sorted(picked), dtype=np.int64)


def build_enzyme_obj(assay, cohort, lab, tr, raw, routes_avail, fams_all, fams_a1):
  is_pg20 = (cohort == "PG20")
  allkeys = sorted(set(lab) | set(tr))
  idx = {m: i for i, m in enumerate(allkeys)}
  n = len(allkeys)
  parsed = [parse_mut(m) for m in allkeys]
  pos = np.array([p[1] if p else -1 for p in parsed], dtype=np.int64)
  wt_idx = np.array([AAIDX.get(p[0], -1) if p else -1 for p in parsed], dtype=np.int64)
  aa_idx = np.array([AAIDX.get(p[2], -1) if p else -1 for p in parsed], dtype=np.int64)
  y = np.array([lab[m] if m in lab else tr[m] for m in allkeys], dtype=np.float64)

  tr100_idx = np.array([idx[m] for m in sorted(tr)], dtype=np.int64)
  tr100_set = set(tr100_idx.tolist())
  ev100_idx = np.array([idx[m] for m in sorted(lab) if idx[m] not in tr100_set], dtype=np.int64)

  z_mat = np.full((len(routes_avail), n), np.nan, dtype=np.float64)
  z_routes = {}
  for ri, rt in enumerate(routes_avail):
    d = raw[rt]
    ks = [m for m in allkeys if m in d]
    arr = np.full(n, np.nan, dtype=np.float64)
    if ks:
      arr[[idx[m] for m in ks]] = zscore(SIGN[rt] * np.array([d[m] for m in ks], dtype=np.float64))
    z_routes[rt] = arr
    z_mat[ri] = arr

  def build_fam_mat(fdef_base):
    fnames = sorted(fdef_base)
    mats, used_def = [], {}
    for f in fnames:
      rs = [r for r in fdef_base[f] if np.all(np.isfinite(z_routes[r][ev100_idx]))]
      used_def[f] = rs
      M = np.vstack([z_routes[r] for r in rs])
      ok = np.all(np.isfinite(M), axis=0)
      arr = np.full(n, np.nan, dtype=np.float64)
      if ok.sum() > 0:
        arr[ok] = zscore(M[:, ok].mean(axis=0))
      mats.append(arr)
    return fnames, np.column_stack(mats), used_def

  f5_names, X_f5_sel, fd5 = build_fam_mat(fams_all)
  fA1_names, X_fA1, fdA1 = build_fam_mat(fams_a1 if is_pg20 else fams_all)
  f4_def = {k: v for k, v in (fams_a1 if is_pg20 else fams_all).items() if k != "F5_stab"}
  f4_names, X_f4, fd4 = build_fam_mat(f4_def)

  # Kish prior
  raw_k = {}
  for f in fA1_names:
    mems = fdA1[f]
    mf = len(mems)
    M = np.vstack([z_routes[r] for r in mems])
    sh = np.all(np.isfinite(M), axis=0)
    if mf == 1:
      neff = 1.0
    else:
      C = np.nan_to_num(np.corrcoef(M[:, sh]), nan=0.0)
      off = (C.sum() - mf) / (mf * (mf - 1.0))
      neff = mf / (1.0 + (mf - 1.0) * max(float(off), 0.0))
    degs = []
    for r in mems:
      vals = z_routes[r][sh]
      _, cnt = np.unique(vals, return_counts=True)
      mx = int(cnt.max())
      frac = mx / float(vals.size) if mx > 2 else 0.0
      degs.append(max(0.05, 1.0 - frac))
    raw_k[f] = neff * float(np.mean(degs))
  tot_k = sum(raw_k.values()) or 1.0
  kish_w0 = np.array([raw_k[f] / tot_k for f in fA1_names], dtype=np.float64)

  sd_A1 = np.full(n, np.nan, dtype=np.float64)
  ok_sd = np.all(np.isfinite(X_fA1), axis=1)
  sd_A1[ok_sd] = X_fA1[ok_sd].std(axis=1, ddof=0)

  s2b_all = np.nanmean(z_mat, axis=0)
  s3_all = np.nanmean(X_fA1, axis=1)
  esm2_all = z_routes["esm_zeroshot_esm2"]

  lab_idx = np.array([idx[m] for m in sorted(lab)], dtype=np.int64)
  keep = (
    np.all(np.isfinite(X_f5_sel[lab_idx]), axis=1)
    & np.all(np.isfinite(X_fA1[lab_idx]), axis=1)
    & np.all(np.isfinite(X_f4[lab_idx]), axis=1)
    & np.all(np.isfinite(z_mat[:, lab_idx]), axis=0)
  )
  univ = lab_idx[keep]

  return {
    "assay": assay, "cohort": cohort, "n": n, "pos": pos, "wt_idx": wt_idx, "aa_idx": aa_idx, "y": y,
    "tr100_idx": tr100_idx, "ev100_idx": ev100_idx, "univ": univ,
    "z_mat": z_mat, "X_f5_sel": X_f5_sel, "X_fA1": X_fA1, "X_f4": X_f4,
    "kish_w0": kish_w0, "sd_A1": sd_A1, "s2b_all": s2b_all, "s3_all": s3_all, "esm2_all": esm2_all,
    "routes_avail": routes_avail,
  }


def eval_split_all_15_arms(E: dict, tr_idx: np.ndarray, ev_idx: np.ndarray) -> dict[str, float]:
  assert len(set(tr_idx.tolist()) & set(ev_idx.tolist())) == 0, "LEAKAGE: train & eval overlap!"
  ok_tr = np.all(np.isfinite(E["X_f5_sel"][tr_idx]), axis=1) & np.all(np.isfinite(E["X_fA1"][tr_idx]), axis=1) & np.all(np.isfinite(E["X_f4"][tr_idx]), axis=1)
  tr = tr_idx[ok_tr]
  ok_ev = np.all(np.isfinite(E["X_fA1"][ev_idx]), axis=1) & np.all(np.isfinite(E["X_f4"][ev_idx]), axis=1)
  ev = ev_idx[ok_ev]

  ytr, yev = E["y"][tr], E["y"][ev]
  pos_tr, pos_ev = E["pos"][tr], E["pos"][ev]
  folds = make_pos_folds_local(pos_tr, 5)
  n_tr = tr.size
  all_loc = np.arange(n_tr)

  # 1. A1
  Xf5_tr = E["X_f5_sel"][tr]
  XfA1_tr, XfA1_ev = E["X_fA1"][tr], E["X_fA1"][ev]
  best_l5, best_r5 = 0.5, -9.0
  if len(folds) >= 2:
    preds, ys = {l: [] for l in LAM_GRID}, {l: [] for l in LAM_GRID}
    for fl in folds:
      m = np.ones(n_tr, dtype=bool); m[fl] = False
      rh = col_spearmans(Xf5_tr[all_loc[m]], ytr[all_loc[m]])
      for l in LAM_GRID:
        w = method_c_vec(rh, l)
        preds[l].extend((Xf5_tr[fl] @ w).tolist())
        ys[l].extend(ytr[fl].tolist())
    for l in LAM_GRID:
      if len(preds[l]) >= 10:
        r = spearman(np.array(preds[l]), np.array(ys[l]))
        if math.isfinite(r) and r > best_r5 + 1e-12:
          best_r5, best_l5 = r, l
  wA1 = method_c_vec(col_spearmans(XfA1_tr, ytr), best_l5)
  sc_A1 = XfA1_ev @ wA1

  # 2. ActChip-Pure4Fam
  Xf4_tr, Xf4_ev = E["X_f4"][tr], E["X_f4"][ev]
  best_l4, best_r4 = 0.5, -9.0
  if len(folds) >= 2:
    preds, ys = {l: [] for l in LAM_GRID}, {l: [] for l in LAM_GRID}
    for fl in folds:
      m = np.ones(n_tr, dtype=bool); m[fl] = False
      rh = col_spearmans(Xf4_tr[all_loc[m]], ytr[all_loc[m]])
      for l in LAM_GRID:
        w = method_c_vec(rh, l)
        preds[l].extend((Xf4_tr[fl] @ w).tolist())
        ys[l].extend(ytr[fl].tolist())
    for l in LAM_GRID:
      if len(preds[l]) >= 10:
        r = spearman(np.array(preds[l]), np.array(ys[l]))
        if math.isfinite(r) and r > best_r4 + 1e-12:
          best_r4, best_l4 = r, l
  w4 = method_c_vec(col_spearmans(Xf4_tr, ytr), best_l4)
  sc_P4 = Xf4_ev @ w4

  # 3. Kish-LCB
  sd_tr, sd_ev = E["sd_A1"][tr], E["sd_A1"][ev]
  w0 = E["kish_w0"]
  best_lk, best_bk, best_rk = 0.5, 0.0, -9.0
  if len(folds) >= 2:
    fold_rh = []
    for fl in folds:
      m = np.ones(n_tr, dtype=bool); m[fl] = False
      fold_rh.append((fl, col_spearmans(XfA1_tr[all_loc[m]], ytr[all_loc[m]])))
    for l in LAM_GRID:
      for b in BETA_GRID:
        pr, yy = [], []
        for fl, rh in fold_rh:
          w = method_c_vec(rh, l, w0=w0)
          pr.extend((XfA1_tr[fl] @ w - b * sd_tr[fl]).tolist())
          yy.extend(ytr[fl].tolist())
        if len(pr) >= 10:
          r = spearman(np.array(pr), np.array(yy))
          if math.isfinite(r) and r > best_rk + 1e-12:
            best_rk, best_lk, best_bk = r, l, b
  wk = method_c_vec(col_spearmans(XfA1_tr, ytr), best_lk, w0=w0)
  sc_Kish = XfA1_ev @ wk - best_bk * sd_ev

  # 4. S3_Uniform5Fam (zero-label uniform average of exact same 5 family features)
  sc_s3 = E["s3_all"][ev]

  # 5. OrdinaryRidge_5fam (L2 Ridge using ONLY the exact same 5 family features, no one-hot)
  sc_ord_ridge5 = ordinary_ridge_cv_predict(XfA1_tr, XfA1_ev, ytr, folds)

  # 6-10. Hsu_AugRidge, PL_RankNet, ERA
  OH_tr, OH_te = build_hsu_onehot(pos_tr, E["wt_idx"][tr], E["aa_idx"][tr], pos_ev, E["wt_idx"][ev], E["aa_idx"][ev])
  Z5_tr, Z5_te = XfA1_tr, XfA1_ev
  mu5, sd5 = Z5_tr.mean(axis=0), np.where(Z5_tr.std(axis=0) < 1e-8, 1.0, Z5_tr.std(axis=0))
  Z5_tr_s, Z5_te_s = (Z5_tr - mu5) / sd5, (Z5_te - mu5) / sd5

  Ze_tr, Ze_te = E["esm2_all"][tr][:, None], E["esm2_all"][ev][:, None]
  mue, sde = Ze_tr.mean(axis=0), np.where(Ze_tr.std(axis=0) < 1e-8, 1.0, Ze_tr.std(axis=0))
  Ze_tr_s, Ze_te_s = (Ze_tr - mue) / sde, (Ze_te - mue) / sde

  sc_hsu5 = hsu_aug_ridge_fit_predict(OH_tr, OH_te, Z5_tr, Z5_te, ytr, folds)
  sc_hsue = hsu_aug_ridge_fit_predict(OH_tr, OH_te, Ze_tr, Ze_te, ytr, folds)
  sc_pl5 = pl_ranknet_predict(Z5_tr_s, ytr, Z5_te_s, lam=1.0)
  sc_ple = pl_ranknet_predict(Ze_tr_s, ytr, Ze_te_s, lam=1.0)
  sc_era5 = era_predict(Z5_tr_s, ytr, Z5_te_s, rho=1.0)

  # 11. ESM2-Ridge
  sc_esm_ridge = esm2_pos_ridge_predict(pos_tr, E["esm2_all"][tr], ytr, pos_ev, E["esm2_all"][ev], folds)

  # 12-13. BestRoute & BestFamily
  routes_avail = E["routes_avail"]
  rt_rhos = []
  for ri in range(len(routes_avail)):
    v = E["z_mat"][ri, tr]
    ok = np.isfinite(v)
    r = spearman(v[ok], ytr[ok]) if ok.sum() >= 5 else -9.0
    rt_rhos.append((r if math.isfinite(r) else -9.0, routes_avail[ri], ri))
  best_ri = sorted(rt_rhos, key=lambda x: (-x[0], x[1]))[0][2]
  sc_br = E["z_mat"][best_ri, ev]

  fm_rhos = col_spearmans(XfA1_tr, ytr)
  best_fi = int(np.argmax(fm_rhos))
  sc_bf = XfA1_ev[:, best_fi]

  # 14-15. S2b & S1_ESM2
  sc_s2b = E["s2b_all"][ev]
  sc_esm2 = E["esm2_all"][ev]

  return {
    "A1": spearman(sc_A1, yev),
    "ActChip-Pure4Fam": spearman(sc_P4, yev),
    "Kish-LCB": spearman(sc_Kish, yev),
    "S3_Uniform5Fam": spearman(sc_s3, yev),
    "OrdinaryRidge_5fam": spearman(sc_ord_ridge5, yev),
    "Hsu_AugRidge_5fam": spearman(sc_hsu5, yev),
    "Hsu_AugRidge_ESM2": spearman(sc_hsue, yev),
    "PL_RankNet_5fam": spearman(sc_pl5, yev),
    "PL_RankNet_ESM2": spearman(sc_ple, yev),
    "ERA_5fam": spearman(sc_era5, yev),
    "ESM2-Ridge": spearman(sc_esm_ridge, yev),
    "BestRoute": spearman(sc_br, yev),
    "BestFamily": spearman(sc_bf, yev),
    "S2b": spearman(sc_s2b, yev),
    "S1_ESM2": spearman(sc_esm2, yev),
  }


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--tier2-root", required=True, type=Path)
  ap.add_argument("--out-dir", required=True, type=Path)
  ap.add_argument("--permissive", action="store_true")
  args = ap.parse_args()

  t0 = time.time()
  args.out_dir.mkdir(parents=True, exist_ok=True)
  pg20_dir = args.tier2_root / "data" / "pg20"
  ca_dir = args.tier2_root / "data" / "pg30_cohort_a"

  routes_avail = [
    "esm_zeroshot_esm2", "esm_zeroshot_esm1v", "esm_zeroshot_esm1b",
    "tranception", "tranception_retrieval", "gemme", "saprot",
    "thermompnn", "thermompnn_d", "rasp", "janusddg",
  ]
  if not args.permissive:
    routes_avail += ["esmc_zeroshot", "esm3_zeroshot", "protssn"]

  fams_all = {
    "F1_seq": [r for r in ("esm_zeroshot_esm2", "esm_zeroshot_esm1v", "esm_zeroshot_esm1b", "esmc_zeroshot", "esm3_zeroshot") if r in routes_avail],
    "F2_retr": ["tranception", "tranception_retrieval"],
    "F3_evol": ["gemme"],
    "F4_struct": [r for r in ("protssn", "saprot") if r in routes_avail],
    "F5_stab": ["thermompnn", "thermompnn_d", "rasp", "janusddg"],
  }
  fams_a1 = dict(fams_all)
  fams_a1["F2_retr"] = ["tranception_retrieval"]

  assays20 = sorted(json.loads((pg20_dir / "cohort_b_assays.json").read_text(encoding="utf-8"))["assays"])
  te_cl, tr_cl = {}, {}
  with (ca_dir / "TEST_LABELS_RESTRICTED.csv").open("r", encoding="utf-8-sig") as fh:
    for r in csv.DictReader(fh):
      te_cl.setdefault(r["assay_id"], {})[r["mutation"]] = float(r["DMS_score"])
  with (ca_dir / "TRAIN_LABELS_N100.csv").open("r", encoding="utf-8-sig") as fh:
    for r in csv.DictReader(fh):
      tr_cl.setdefault(r["assay_id"], {})[r["mutation"]] = float(r["DMS_score"])

  objs = {}
  for a in assays20:
    lab = {}
    with (pg20_dir / "09_labels" / f"{a}.csv").open("r", encoding="utf-8-sig") as fh:
      for r in csv.DictReader(fh):
        lab[r["mutant"].strip()] = float(r["DMS_score"])
    tr = {}
    with (pg20_dir / "10_training" / f"{a}.train100.csv").open("r", encoding="utf-8-sig") as fh:
      for r in csv.DictReader(fh):
        tr[r["mutant"].strip()] = float(r["DMS_score"])
    raw = {rt: parse_csv_col(pg20_dir / "l3_route_scores" / f"{a}.{rt}__{rt}.csv", MAINCOL.get(rt)) for rt in routes_avail}
    objs[a] = build_enzyme_obj(a, "PG20", lab, tr, raw, routes_avail, fams_all, fams_a1)

  for a in CL10_ASSAYS:
    tag = CA_TAG[a]
    raw = {}
    for rt in routes_avail:
      d1 = parse_csv_col(ca_dir / "raw_route_scores" / f"{tag}.{rt}.csv", MAINCOL.get(rt))
      raw[rt] = d1 if len(d1) > 1 else parse_csv_col(ca_dir / "ext10_runs" / f"{a}.{rt}.csv", MAINCOL.get(rt))
    objs[a] = build_enzyme_obj(a, "CL10", te_cl[a], tr_cl[a], raw, routes_avail, fams_all, fams_a1)

  assays30 = sorted(objs.keys())
  print(f"[LowN] Loaded 30 enzymes ({len(routes_avail)} routes) in {time.time() - t0:.1f}s", flush=True)

  # Part A: default train100 anchor
  tr100_per_enz = {}
  for a in assays30:
    E = objs[a]
    tr100_per_enz[a] = {k: round(v, 6) for k, v in eval_split_all_15_arms(E, E["tr100_idx"], E["ev100_idx"]).items()}

  a1_20 = float(np.mean([tr100_per_enz[a]["A1"] for a in assays20]))
  a1_30 = float(np.mean([tr100_per_enz[a]["A1"] for a in assays30]))
  print(f"[LowN] Default train100 anchor: PG20 A1={a1_20:.6f} | PG30 A1={a1_30:.6f}", flush=True)
  if not args.permissive:
    assert abs(a1_20 - 0.520936) < 1e-5, a1_20
    assert abs(a1_30 - 0.533031) < 1e-5, a1_30

  # Part B: 20-seed x 6-budget site-dispersed sweep
  raw_curves = {a: {N: {arm: [] for arm in ARMS_15} for N in BUDGETS} for a in assays30}
  per_seed_rows = []
  t_sw = time.time()
  for ei, a in enumerate(assays30, 1):
    E = objs[a]
    univ = E["univ"]
    pos_u = E["pos"][univ]
    n_u = univ.size
    for N in BUDGETS:
      for seed in SEEDS_20:
        rng = np.random.default_rng(seed * 1000003 + N * 7919 + zlib.crc32(a.encode("utf-8")) % 100000)
        pick_loc = site_dispersed_draw(n_u, pos_u, N, rng)
        mask = np.ones(n_u, dtype=bool)
        mask[pick_loc] = False
        res = eval_split_all_15_arms(E, univ[pick_loc], univ[mask])
        row = {"assay": a, "cohort": E["cohort"], "N": N, "seed": seed}
        for arm in ARMS_15:
          raw_curves[a][N][arm].append(res[arm])
          row[arm] = round(res[arm], 6)
        per_seed_rows.append(row)
    if ei % 5 == 0 or ei == len(assays30):
      print(f"[LowN] ({ei:2d}/30) {a:38s} elapsed={time.time() - t_sw:.1f}s", flush=True)

  pd.DataFrame(per_seed_rows).to_csv(
    args.out_dir / "pg20_pg30_fewshot_20seed_15arms_per_enzyme_per_seed.tsv.gz",
    sep="\t", index=False, compression="gzip",
  )

  # Aggregate & compute paired enzyme-level contrasts
  key_pairs = [
    ("A1", "S2b"),
    ("A1", "S3_Uniform5Fam"),
    ("A1", "OrdinaryRidge_5fam"),
    ("A1", "Hsu_AugRidge_5fam"),
    ("A1", "Hsu_AugRidge_ESM2"),
    ("Kish-LCB", "S2b"),
    ("Kish-LCB", "S3_Uniform5Fam"),
    ("Kish-LCB", "OrdinaryRidge_5fam"),
    ("OrdinaryRidge_5fam", "S2b"),
    ("OrdinaryRidge_5fam", "S3_Uniform5Fam"),
    ("OrdinaryRidge_5fam", "Hsu_AugRidge_5fam"),
    ("S3_Uniform5Fam", "S2b"),
    ("Hsu_AugRidge_5fam", "S2b"),
  ]

  summary_rows = []
  paired_rows = []
  full_json = {"permissive": bool(args.permissive), "n_routes": len(routes_avail), "train100": {}, "curves": {}}

  for ptag, alist in [("PG20", assays20), ("PG30", assays30)]:
    # train100 summary
    t100_arms = {}
    for arm in ARMS_15:
      vs = [tr100_per_enz[a][arm] for a in alist]
      t100_arms[arm] = {"mean_rho": round(float(np.mean(vs)), 6), "median_rho": round(float(np.median(vs)), 6), "ci95": boot_ci_mean(vs)}
    t100_pairs = {}
    for a_arm, b_arm in key_pairs:
      t100_pairs[f"{a_arm}_vs_{b_arm}"] = paired_stats_vec([tr100_per_enz[a][a_arm] for a in alist], [tr100_per_enz[a][b_arm] for a in alist])
    full_json["train100"][ptag] = {"arms": t100_arms, "paired_contrasts": t100_pairs}

    # 20-seed curve summary
    full_json["curves"][ptag] = {}
    for N in BUDGETS:
      enz_means = {arm: [float(np.mean(raw_curves[a][N][arm])) for a in alist] for arm in ARMS_15}
      arm_sum = {}
      for arm in ARMS_15:
        em = enz_means[arm]
        seed_panel_means = [float(np.mean([raw_curves[a][N][arm][si] for a in alist])) for si in range(len(SEEDS_20))]
        ci = boot_ci_mean(em)
        arm_sum[arm] = {
          "mean_rho": round(float(np.mean(em)), 6),
          "median_enzyme_rho": round(float(np.median(em)), 6),
          "seed_sd_20": round(float(np.std(seed_panel_means, ddof=1)), 6),
          "ci95_lo": ci[0],
          "ci95_hi": ci[1],
        }
        summary_rows.append({"panel": ptag, "N": N, "n_enzymes": len(alist), "n_seeds": len(SEEDS_20), "arm": arm, **arm_sum[arm]})

      pdict = {}
      for a_arm, b_arm in key_pairs:
        st = paired_stats_vec(enz_means[a_arm], enz_means[b_arm], nboot=NBOOT, seed=SEED + N)
        pdict[f"{a_arm}_vs_{b_arm}"] = st
        paired_rows.append({"panel": ptag, "N": N, "contrast": f"{a_arm}_vs_{b_arm}", "arm_a": a_arm, "arm_b": b_arm, **st})
      full_json["curves"][ptag][f"N={N}"] = {
        "arms": arm_sum,
        "paired_contrasts": pdict,
        "per_enzyme_20seed_mean": {a: {arm: round(float(np.mean(raw_curves[a][N][arm])), 6) for arm in ARMS_15} for a in alist},
      }

  pd.DataFrame(summary_rows).to_csv(args.out_dir / "pg20_pg30_fewshot_20seed_15arms_summary.tsv", sep="\t", index=False)
  pd.DataFrame(paired_rows).to_csv(args.out_dir / "pg20_pg30_fewshot_20seed_15arms_paired_contrasts.tsv", sep="\t", index=False)
  (args.out_dir / "pg20_pg30_fewshot_20seed_15arms_full.json").write_text(json.dumps(full_json, indent=2), encoding="utf-8")

  # Print clean digest for PG30
  print(f"\n[LowN] DONE in {time.time() - t0:.1f}s! PG30 Key Arms (20-seed mean rho):")
  print(f"{'N':>4s} | {'A1':>8s} | {'KishLCB':>8s} | {'S2b(0L)':>8s} | {'S3_5F(0L)':>9s} | {'OrdRidge5':>9s} | {'HsuAug5':>8s}")
  for N in BUDGETS:
    ar = full_json["curves"]["PG30"][f"N={N}"]["arms"]
    print(f"{N:4d} | {ar['A1']['mean_rho']:8.6f} | {ar['Kish-LCB']['mean_rho']:8.6f} | {ar['S2b']['mean_rho']:8.6f} | "
       f"{ar['S3_Uniform5Fam']['mean_rho']:9.6f} | {ar['OrdinaryRidge_5fam']['mean_rho']:9.6f} | {ar['Hsu_AugRidge_5fam']['mean_rho']:8.6f}")
  print("\nPG30 Key Paired Contrasts (A1 vs S2b, S3_Uniform5Fam, OrdinaryRidge_5fam, Hsu_AugRidge_5fam):")
  for N in BUDGETS:
    pc = full_json["curves"]["PG30"][f"N={N}"]["paired_contrasts"]
    for c in ["A1_vs_S2b", "A1_vs_S3_Uniform5Fam", "A1_vs_OrdinaryRidge_5fam", "A1_vs_Hsu_AugRidge_5fam", "OrdinaryRidge_5fam_vs_S3_Uniform5Fam"]:
      s = pc[c]
      print(f" N={N:3d} {c:38s}: d={s['mean_delta']:+.6f} [{s['boot_ci95_lo']:+.6f}, {s['boot_ci95_hi']:+.6f}] p={s['wilcoxon_p']:.6f} {s['w_t_l']}")


if __name__ == "__main__":
  main()
