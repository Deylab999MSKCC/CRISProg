"""Small shared helpers."""
import time

import numpy as np


def log(msg):
    print(time.strftime("[%H:%M:%S] ") + msg, flush=True)


def natural_key(s):
    return (0, int(s), "") if str(s).isdigit() else (1, 0, str(s))


def benjamini_hochberg(p):
    """BH-adjusted p-values; NaN stays NaN."""
    p = np.asarray(p, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = ~np.isnan(p)
    m = int(ok.sum())
    if m == 0:
        return out
    pv = p[ok]
    order = np.argsort(pv)
    ranked = pv[order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adj = np.empty(m)
    adj[order] = np.minimum(ranked, 1.0)
    out[ok] = adj
    return out


def is_hit(res, a):
    """Hits of an association table: FDR < association.fdr, |effect_sd| >= association.min_effect and, when the
    table has the random-gene comparison, fdr_vs_background < association.fdr in the same direction."""
    import pandas as pd
    num = lambda c: pd.to_numeric(res[c], errors="coerce")
    eff = num("effect_sd")
    h = (num("fdr") < a["fdr"]) & (eff.abs() >= (a.get("min_effect") or 0))
    if "fdr_vs_background" in res.columns:
        h &= (num("fdr_vs_background") < a["fdr"]) & (np.sign(num("t_vs_background")) == np.sign(eff))
    return h.fillna(False).to_numpy(dtype=bool)


def hit_rule(a):
    """The hit rule in words, e.g. 'FDR < 0.05 and |effect| >= 0.2 SD'."""
    return f"FDR < {a['fdr']:g}" + (f" and |effect| >= {a['min_effect']:g} SD" if a.get("min_effect") else "")
