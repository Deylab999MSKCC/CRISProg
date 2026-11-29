"""Random-gene comparison: does a perturbation move a program more than random genes of the same expression?

Strong perturbations shift thousands of genes a little, by how highly they are expressed (e.g. the most abundant
mRNAs go down, the rest up slightly). Every gene set with a program's expression profile picks that up, so the
plain test alone calls it a hit for almost every program. So, for each program:

  1. `background.n_sets` (50) random gene sets of the same size: each program gene is replaced by a random gene of
     the same expression bin (`background.bins` quantile bins of mean normalized expression over the analyzed
     cells), never one of the program's own genes, no gene twice in a set; when a program fills most of its bin
     (e.g. ribosomal genes at the top), the rest comes from the nearest bins
  2. the sets are scored in the same AUCell run as the programs (score step: background_set_scores.h5)
  3. every perturbation is tested on every set with the same model as the programs (OLS effect_sd)
  4. t = (program effect - mean set effect) / (SD of set effects * sqrt(1 + 1/K)), compared with a t distribution
     with K - 1 degrees of freedom (the test for one new value against K values: it accounts for how much random
     gene sets differ from each other, and for estimating that spread from K sets) -> p_vs_background, then
     BH over the tests -> fdr_vs_background

A hit needs the plain test (fdr), this test (fdr_vs_background) and the same direction in both. No wild-type or
control cells are needed: the random sets are measured in the same cells. Calibration: each random set in turn is
compared with the other sets of its program; about 5% should reach p < 0.05 (calibration.tsv).

Candidate genes: background.genes (one per line) if given, else programs.background, else every measured gene;
the program's own genes are always added to the binning. Genes with zero mean are never drawn.
"""
import os

import numpy as np
import pandas as pd

from .utils import log

SEP = ":"          # background set name: bg<k>:<program>


def mean_expression(X, genes):
    """Mean of the normalized matrix per gene (first occurrence of duplicated names)."""
    m = np.asarray(X.mean(axis=0)).ravel()
    s = pd.Series(m, index=pd.Index(genes).astype(str))
    return s[~s.index.duplicated()]


def candidate_genes(cfg):
    """Gene list file for the background sets: background.genes, else programs.background, else None (all)."""
    for f in (cfg["background"]["genes"], cfg["programs"]["background"]):
        if f:
            if not os.path.exists(f):
                raise SystemExit(f"background gene list {f} not found")
            with open(f) as fh:
                return f, {g.strip() for g in fh.read().split() if g.strip()}
    return None, None


def matched_sets(programs, expr, n_sets, n_bins, seed, candidates=None):
    """programs: {program: measured genes}; expr: mean expression per gene.
    Returns ({bg<k>:<program>: genes}, DataFrame of set sizes / genes that could not be matched)."""
    e = expr[expr > 0]
    prog_genes = {g for gl in programs.values() for g in gl}
    if candidates is not None:
        e = e[e.index.isin(candidates | prog_genes)]
    n_bins = int(max(1, min(n_bins, len(e) // 5)))
    bins = pd.Series(pd.qcut(e.rank(method="first"), n_bins, labels=False), index=e.index).astype(int)
    by_bin = {b: bins.index[bins.to_numpy() == b].to_numpy() for b in range(n_bins)}
    rng = np.random.default_rng(seed)
    sets, rows = {}, []
    for p, gl in programs.items():
        own = set(gl)
        gb = bins.reindex(gl).dropna().astype(int)
        need = gb.value_counts()
        pools = {b: np.array([g for g in by_bin[b] if g not in own]) for b in range(n_bins)}
        borrowed = unmatched = 0
        for k in range(1, n_sets + 1):
            pick = []
            for b, c in need.items():
                c, got = int(c), []
                for dist in range(n_bins):              # own bin first; if it runs out, the nearest bins
                    for bb in sorted({b - dist, b + dist}):
                        if 0 <= bb < n_bins and len(got) < c:
                            pool = np.setdiff1d(pools[bb], got + pick)
                            take = rng.choice(pool, min(c - len(got), len(pool)), replace=False) if len(pool) else []
                            got += list(take)
                            if dist and k == 1:
                                borrowed += len(take)
                    if len(got) >= c:
                        break
                pick += got
                if k == 1:
                    unmatched += c - len(got)
            sets[f"bg{k}{SEP}{p}"] = pick
        rows.append(dict(program=p, n_genes=len(gl), n_binned=len(gb), set_size=len(pick),
                         from_nearby_bins=borrowed, unmatched=unmatched))
    return sets, pd.DataFrame(rows), n_bins


def build(cfg, A, programs, out):
    """Background sets for the scored programs; writes background_sets.tsv and background_set_sizes.tsv."""
    b = cfg["background"]
    seed = b["seed"] if b["seed"] is not None else cfg["association"]["seed"]
    src, cand = candidate_genes(cfg)
    expr = mean_expression(A.X, A.genes)
    sets, sizes, n_bins = matched_sets(programs, expr, b["n_sets"], b["bins"], seed, cand)
    pd.DataFrame([(s, s.split(SEP, 1)[1], g) for s, gl in sets.items() for g in gl],
                 columns=["set", "program", "gene"]).to_csv(os.path.join(out, "background_sets.tsv"), sep="\t",
                                                             index=False)
    sizes.to_csv(os.path.join(out, "background_set_sizes.tsv"), sep="\t", index=False)
    log(f"background: {b['n_sets']} expression-matched random gene sets per program ({len(sets):,} sets, "
        f"{n_bins} expression bins, candidates: {os.path.basename(src) if src else 'all measured genes'})"
        + (f"; {int((sizes.from_nearby_bins > 0).sum())} programs fill most of an expression bin, so part of "
           f"their matches come from the nearest bins (background_set_sizes.tsv)" if sizes.from_nearby_bins.sum() else ""))
    return sets


def save_set_scores(S, path):
    """cells x sets scores -> HDF5 (float32): scores, cells, sets."""
    import h5py
    with h5py.File(path, "w") as f:
        f.create_dataset("scores", data=S.to_numpy(dtype=np.float32), compression="gzip", compression_opts=1,
                         chunks=(min(len(S), 4096), min(S.shape[1], 64)))
        f["cells"] = S.index.astype(str).to_numpy().astype("S")
        f["sets"] = S.columns.astype(str).to_numpy().astype("S")


def load_set_scores(path, cells, programs):
    """-> (cells x sets array in the order of `cells`, set names, owner program per set); only the sets of
    `programs`."""
    import h5py
    with h5py.File(path, "r") as f:
        names = f["sets"][:].astype(str)
        owner = np.array([n.split(SEP, 1)[1] for n in names])
        keep = np.flatnonzero(np.isin(owner, list(programs)))
        pos = pd.Series(np.arange(f["cells"].shape[0]), index=f["cells"][:].astype(str))
        miss = pd.Index(cells).difference(pos.index)
        if len(miss):
            raise SystemExit(f"{path}: {len(miss):,} analyzed cells have no background scores; rerun the score step")
        M = f["scores"][:, keep] if len(keep) < len(names) else f["scores"][:]
    return M[pos[cells].to_numpy()].astype(float), names[keep], owner[keep]


def compare(eff, set_eff, owner, programs):
    """eff: units x programs effect_sd; set_eff: units x sets; owner: program of each set.
    -> dict of units x programs arrays (background_mean, background_sd, n_background, t_vs_background,
    p_vs_background) and the calibration (share of random sets with p < 0.05 against the other sets of their
    program, per program)."""
    from scipy import stats
    T, P = eff.shape
    out = {k: np.full((T, P), np.nan) for k in ("background_mean", "background_sd", "n_background",
                                                 "t_vs_background", "p_vs_background")}
    cal = np.full(P, np.nan)
    for j, p in enumerate(programs):
        E = set_eff[:, owner == p]
        ok = np.isfinite(E)
        K = ok.sum(axis=1).astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            m = np.nansum(E, axis=1) / K
            sd = np.sqrt(np.nansum((E - m[:, None]) ** 2, axis=1) / (K - 1))
            t = (eff[:, j] - m) / (sd * np.sqrt(1 + 1 / K))
        good = K >= 3
        pv = np.where(good, 2 * stats.t.sf(np.abs(t), np.maximum(K - 1, 1)), np.nan)
        out["background_mean"][:, j], out["background_sd"][:, j], out["n_background"][:, j] = m, sd, K
        out["t_vs_background"][:, j], out["p_vs_background"][:, j] = np.where(good, t, np.nan), pv
        if E.shape[1] >= 4:                     # leave-one-out: each set against the others
            S1, S2, Kf = np.nansum(E, axis=1)[:, None], np.nansum(E ** 2, axis=1)[:, None], K[:, None]
            with np.errstate(invalid="ignore", divide="ignore"):
                m_o = (S1 - E) / (Kf - 1)
                v_o = (S2 - E ** 2 - (Kf - 1) * m_o ** 2) / (Kf - 2)
                t_o = (E - m_o) / (np.sqrt(np.maximum(v_o, 0)) * np.sqrt(1 + 1 / (Kf - 1)))
                p_o = 2 * stats.t.sf(np.abs(t_o), np.maximum(Kf - 2, 1))
            v = p_o[ok & (Kf >= 4) & np.isfinite(p_o)]
            cal[j] = float((v < 0.05).mean()) if len(v) else np.nan
    return out, cal
