"""Do the tables of #2176 support their own words? 23 December 2026, @sergey-nechaev with Claude Code.
    python3 -I T-2176-table-check.py DIR     DIR: the derived_*.csv files of the PR. Needs SciPy.
Reads only the published summary tables. It does not touch sound or the Hugging Face tables."""
import csv, sys
from collections import Counter
from pathlib import Path
from scipy.stats import norm, poisson
D = Path(sys.argv[1]); rd = lambda n: list(csv.DictReader(open(D/f"derived_{n}.csv", encoding="utf-8"))); F = float
print("1. audit rows whose estimate lies outside its own ci95 columns")
A = rd("38_hypothesis_audit")
for r in A:
    if r["ci95_low"] and not F(r["ci95_low"]) <= F(r["estimate"]) <= F(r["ci95_high"]): print("  ", r["id"], r["estimate"], r["ci95_low"], r["ci95_high"], r["metric_unit"])
c = [r for r in A if "CONFIRM" in r["verdict_on_our_corpus"]]; w = [r for r in c if F(r["p_raw"]) > .05]
print(f"2. verdicts with CONFIRM: {len(c)}; of these p > .05: {len(w)}")
for r in w: print("  ", r["id"], "n", r["n_obs"], "clusters", r["n_clusters"], "est", r["estimate"], "ci", r["ci95_low"], r["ci95_high"], "p", r["p_raw"], r["verdict_on_our_corpus"])
print("3. motifs: Z, implied sd, normal p, Poisson p for the same count and null mean, published q")
M = rd("multiocean_motifs"); print("   every null mean a multiple of 0.1:", all(abs(F(r["bottleneck_null2_t1762_mean"])*10 % 1) < 1e-9 or abs(F(r["bottleneck_null2_t1762_mean"])*10 % 1 - 1) < 1e-9 for r in M), len(M))
pp = []
for r in M:
    k, m, z = F(r["bottleneck_real_dates"]), F(r["bottleneck_null2_t1762_mean"]), F(r["Z_vs_t1762"])
    p = poisson.sf(k-1, m) if m else float("nan"); pp.append(p)
    print("  ", r["view"], r["is_syncopated_non_lostclick"], r["prototype_gaps_ms"][:28], "real", k, "null", m, f"sd {(k-m)/z:.2f} normal {norm.sf(z):.1e} Poisson {p:.1e} q {r['q_fdr_t1762']}")
for v in ("FP_RUBATO", "FP_ABS"):
    x = [p for p, r in zip(pp, M) if r["view"] == v and p == p]
    for m in (170,): print(f"   {v}: Poisson p below .01/{m} (Bonferroni over the 170 candidates): {sum(p < .01/m for p in x)} of {len(x)} with a nonzero null mean")
s = [p for p, r in zip(pp, M) if r["is_syncopated_non_lostclick"] == "True"]; print("   syncopated rows, Poisson p:", [f"{p:.1e}" for p in s])
print("4. click archetypes: O/E divided by number of recordings"); 
for r in rd("click_archetypes"): print("  ", r["n_distinct_recordings"], r["OE_vs_spectral_null"], round(F(r["OE_vs_spectral_null"])/F(r["n_distinct_recordings"]), 3))
print("5. minimal pairs by recording source:", Counter("S04" if r["file"].startswith("sw14") else "other" for r in rd("minimal_pairs")))
