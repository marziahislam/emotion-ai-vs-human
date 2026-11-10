"""Compare human fear judgments against DeepFace scores.

Run from the repository or elsewhere:
    python scripts/compare_psychometrics.py

Required files:
    data/behaviorData.mat
    results/deepface_probs.csv

Outputs:
    results/human_vs_ai_statistics.csv
    results/human_vs_ai_parameter_statistics.csv
    results/human_vs_ai_global_statistics.csv
    results/human_vs_ai_comparison.png
"""
from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.optimize import least_squares
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "behaviorData.mat"
MODEL_CSV = ROOT / "results" / "deepface_probs.csv"
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)

B = 3000  # participant-bootstrap resamples
RNG = np.random.default_rng(42)
CODEL_TO_FEAR = {1: 100, 2: 70, 3: 60, 4: 50, 5: 40, 6: 30, 7: 0}

# Read the fixed model's normalized fear scores for four face identities.
model = pd.read_csv(MODEL_CSV)
score_col = next(
    (c for c in ("p_fear_over_fh", "p_fear_2afc") if c in model.columns),
    None,
)
if score_col is None:
    raise ValueError(f"No fear-score column found. CSV columns: {model.columns.tolist()}")
model["identity"] = model["file"].astype(str).str.split("-").str[0]
model["fear_pct"] = model["file"].astype(str).apply(
    lambda name: int(re.search(r"fe(\d+)", name).group(1))
)
model[score_col] = pd.to_numeric(model[score_col], errors="raise")
model_means = model.groupby("fear_pct")[score_col].mean()

# Each human gets equal weight at each morph level, as in the original script.
mat = loadmat(DATA, squeeze_me=True, struct_as_record=False)
participants = np.atleast_1d(mat["combinedData"]).ravel()
rows = []
for pid, person in enumerate(participants):
    levels = np.atleast_1d(person.codeL).ravel()
    responses = np.atleast_1d(person.vResp).ravel()
    if len(levels) != len(responses):
        raise ValueError(f"Participant {pid}: codeL and vResp have unequal lengths")
    for code, pct in CODEL_TO_FEAR.items():
        used = (levels == code) & (responses > 0)
        if used.any():
            rows.append((pid, pct, np.mean(responses[used] == 1)))

human = pd.DataFrame(rows, columns=["participant", "fear_pct", "prop_fear"])
levels = np.array(sorted(set(human.fear_pct) & set(model_means.index)))
if len(levels) != 7:
    raise ValueError(f"Expected seven shared morph levels, found: {levels.tolist()}")
wide = human.pivot(index="participant", columns="fear_pct", values="prop_fear")
wide = wide.reindex(columns=levels)
if wide.isna().any().any():
    print("Note: some participants are missing levels; available responses are used.")
H = wide.to_numpy(dtype=float)
M = model_means.reindex(levels).to_numpy(dtype=float)
n = len(H)
x = levels / 100.0

# Resample *participants* (their entire response curves), never individual trials.
boot_indices = RNG.integers(0, n, size=(B, n))
with np.errstate(invalid="ignore"):
    boot_human = np.nanmean(H[boot_indices], axis=1)  # B x 7
human_mean = np.nanmean(H, axis=0)
n_at_level = np.sum(np.isfinite(H), axis=0)
human_sem = np.nanstd(H, axis=0, ddof=1) / np.sqrt(n_at_level)

# Contrast = human fear-response proportion minus fixed model fear score.
diff = human_mean - M
boot_diff = boot_human - M
point_low, point_high = np.quantile(boot_diff, [0.025, 0.975], axis=0)

# Global max-T test and simultaneous 95% bands, conditional on the model's
# four fixed identities. Bootstrap errors are centered under the null.
if np.any(human_sem <= 0):
    print("Warning: zero SEM at a level; using unstandardized max difference.")
    observed_max = np.max(np.abs(diff))
    boot_max = np.max(np.abs(boot_human - human_mean), axis=1)
    critical = np.quantile(boot_max, 0.95)
    simultaneous_low = diff - critical
    simultaneous_high = diff + critical
else:
    observed_max = np.max(np.abs(diff / human_sem))
    boot_max = np.max(np.abs((boot_human - human_mean) / human_sem), axis=1)
    critical = np.quantile(boot_max, 0.95)
    simultaneous_low = diff - critical * human_sem
    simultaneous_high = diff + critical * human_sem
p_global = (1 + np.count_nonzero(boot_max >= observed_max)) / (B + 1)

# Fit a two-parameter sigmoid to the average observed points at each level.
# PSE is in % fear; beta is the logistic slope per 0-1 morph fraction.
def fit_curve(y):
    result = least_squares(
        lambda pars: expit(pars[1] * (x - pars[0])) - y,
        x0=[0.5, 10.0],
        bounds=([-0.5, 0.01], [1.5, 100.0]),
        max_nfev=2000,
    )
    return result.x  # PSE as a proportion, logistic beta

h_par = fit_curve(human_mean)
m_par = fit_curve(M)
boot_par = np.array([fit_curve(row) for row in boot_human])
# Convert PSE values from 0-1 into percentages for readability.
h_par[0] *= 100
m_par[0] *= 100
boot_par[:, 0] *= 100
par_names = ["PSE (% fear)", "Logistic slope (beta)"]
par_rows = []
for j, name in enumerate(par_names):
    d = h_par[j] - m_par[j]
    d_boot = boot_par[:, j] - m_par[j]
    ci_lo, ci_hi = np.quantile(d_boot, [0.025, 0.975])
    # Centered bootstrap approximation to a two-sided null test.
    null_errors = boot_par[:, j] - h_par[j]
    p = (1 + np.count_nonzero(np.abs(null_errors) >= abs(d))) / (B + 1)
    par_rows.append(dict(parameter=name, human=h_par[j], DeepFace=m_par[j],
                         human_minus_DeepFace=d, CI95_low=ci_lo,
                         CI95_high=ci_hi, bootstrap_p=p))
par_stats = pd.DataFrame(par_rows)
par_stats.to_csv(OUT / "human_vs_ai_parameter_statistics.csv", index=False)

curve_stats = pd.DataFrame({
    "fear_pct": levels,
    "n_humans": n_at_level,
    "human_mean": human_mean,
    "human_sem": human_sem,
    "DeepFace_mean_score": M,
    "human_minus_DeepFace": diff,
    "pointwise_95_low": point_low,
    "pointwise_95_high": point_high,
    "simultaneous_95_low": simultaneous_low,
    "simultaneous_95_high": simultaneous_high,
})
curve_stats.to_csv(OUT / "human_vs_ai_statistics.csv", index=False)
pd.DataFrame([{
    "n_humans": n,
    "n_model_identities": model["identity"].nunique(),
    "n_bootstrap": B,
    "global_max_statistic": observed_max,
    "global_bootstrap_p": p_global,
    "statistic_type": "raw max difference" if np.any(human_sem <= 0) else "max standardized difference",
}]).to_csv(OUT / "human_vs_ai_global_statistics.csv", index=False)

print(f"\nHuman participants: {n}; DeepFace identities: {model['identity'].nunique()}")
print(f"Global max-statistic = {observed_max:.3f}, bootstrap p = {p_global:.4g}")
print("\nPSYCHOMETRIC PARAMETERS (human minus fixed DeepFace):")
print(par_stats.round(4).to_string(index=False))
print("\nMORPH-LEVEL DIFFERENCES (human minus fixed DeepFace):")
print(curve_stats.round(4).to_string(index=False))
print("\nNote: Bootstrap uncertainty comes from human participants, not AI model")
print("replications or new facial identities. Scores vs responses are not")
print("equivalent measurement types. Interpret slopes/PSEs accordingly.")

# One publication-ready figure: curves (top) and contrast (bottom).
fig, (ax, ax_d) = plt.subplots(
    2, 1, figsize=(8, 8), sharex=True,
    gridspec_kw={"height_ratios": [2.2, 1], "hspace": 0.12}
)
# Individual AI identities reveal whether one face is driving the result.
for identity, part in model.groupby("identity"):
    sub = part.groupby("fear_pct")[score_col].mean().sort_index()
    ax.plot(sub.index, sub.values, ls=":", lw=1.15, alpha=0.35, color="gray")
human_ci = np.quantile(boot_human, [0.025, 0.975], axis=0)
ax.errorbar(levels, human_mean,
            yerr=np.vstack([human_mean - human_ci[0], human_ci[1] - human_mean]),
            fmt="o", capsize=3, color="tab:blue",
            label=f"Humans (N={n}; bootstrap 95% CI)")
ax.plot(levels, M, "s", color="tab:orange", label="DeepFace (4 identities)")
smooth = np.linspace(0, 100, 300)
ax.plot(smooth, expit(h_par[1] * (smooth / 100 - h_par[0] / 100)),
        color="tab:blue", lw=2)
ax.plot(smooth, expit(m_par[1] * (smooth / 100 - m_par[0] / 100)),
        color="tab:orange", lw=2)
ax.axhline(0.5, color="lightgray", ls="--", lw=1)
ax.set_ylabel("Fear response proportion / AI fear score")
ax.set_ylim(-0.05, 1.05)
ax.set_title("Human vs. DeepFace fear judgments")
ax.legend(loc="upper left", fontsize=9)
ax.grid(alpha=0.15)

ax_d.plot(levels, diff, "o-", color="tab:purple", label="Human − DeepFace")
ax_d.fill_between(levels, simultaneous_low, simultaneous_high,
                  color="tab:purple", alpha=0.18, label="95% simultaneous CI")
ax_d.axhline(0, color="gray", ls="--", lw=1)
ax_d.set_xlabel("Fear content of morphed face (%)")
ax_d.set_ylabel("Difference")
ax_d.set_xticks(levels)
ax_d.legend(loc="upper left", fontsize=9)
ax_d.grid(alpha=0.15)
fig.savefig(OUT / "human_vs_ai_comparison.png", dpi=300, bbox_inches="tight")
plt.show()
print("\nSaved results/human_vs_ai_comparison.png and three statistics CSV files.")
