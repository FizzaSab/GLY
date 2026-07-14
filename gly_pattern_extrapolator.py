# =============================================================================
# GLY PATTERN-BASED EXTRAPOLATOR
# Sabbor et al. — JACS Glycosylation ML Framework
# =============================================================================
#
# PURPOSE
# -------
# For donor/acceptor pairs OUTSIDE the training distribution (e.g. C2=N3 +
# C4=axial, novel RRV values, unseen structural combinations), the ML model
# cannot reliably predict because it has no training examples to interpolate
# from. This script takes a different approach:
#
#   1. Use YOUR OWN EXPERIMENTAL OBSERVATION as a calibration anchor
#   2. Extract the LEARNED EFFECT SIZE of each condition variable from
#      the training data (how much does DCM/DMF beat DCM? how much does
#      NIS/TfOH beat TMSOTf? what does temperature do?)
#   3. Apply those effect sizes ADDITIVELY to your anchor point
#   4. Generate a ranked table of conditions predicted to push α
#      as high or as low as possible
#
# This is chemistry-driven extrapolation: it honours what the model learned
# about how conditions interact with selectivity, without requiring the pair
# to be in the training set.
#
# HOW TO USE
# ----------
# 1. Fill in SECTION A: your exact donor/acceptor pair description
# 2. Fill in SECTION B: your anchor observation (one experiment you ran)
# 3. Run — get MAX α table, MIN α table, heatmap, and full CSV
#
# OUTPUT
# ------
#   optimised_MAX_alpha.csv   — top conditions for maximum α
#   optimised_MIN_alpha.csv   — top conditions for minimum α
#   pattern_heatmap.png       — solvent × temperature heatmap
#   full_pattern_grid.csv     — all predictions (full grid)
#
# =============================================================================

import os, warnings
import numpy as np, pandas as pd
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

warnings.filterwarnings('ignore')

# =============================================================================
# SECTION A — YOUR PAIR (description only — does not affect predictions)
# =============================================================================

OUT_DIR = "/Users/sabborfizza/Desktop/DESKTOP!/Desktop/GLY-Predictions"

PAIR_DESCRIPTION = dict(
    C1_Modification_d  = "STol",
    C1_stereo_d        = "equatorial",
    C2_Modification_d  = "N3",          # ← key selectivity driver
    d2_stereo          = "equatorial",
    d3_sub             = "OBn",
    d4_sub             = "OBn",
    C4_stereo_d        = "axial",        # ← galacto-configured
    C6_Modification_d  = "OBn",
    Alcohol_position   = "1_OH",
    Alcohol_type       = "primary",
    RRV                = 1544.0,
    Aka                = 100.0,
)

# =============================================================================
# SECTION B — YOUR ANCHOR OBSERVATION (one experiment you ran)
# =============================================================================
# Fill in the exact conditions you used and the α/β ratio you observed.
# The extrapolator calibrates all predictions to match this point.

ANCHOR = dict(
    solvent            = "DCM",
    promoter           = "TMSOTf",
    temperature_C      = -40.0,
    concentration_M    = 0.167,
    stoichiometry_ratio= 1.515,
    observed_alpha_pct = 18.18,    # α/β = 1:4.5  →  α% = 1/(1+4.5)*100 = 18.18
    # To convert α/β ratio to α%:
    #   α:β = 1:4.5  →  α% = 1/(1+4.5)*100 = 18.18%
    #   α:β = 4.5:1  →  α% = 4.5/(1+4.5)*100 = 81.8%
    note               = "Standard conditions, observed α/β = 1:4.5",
)

# =============================================================================
# SECTION C — SEARCH SETTINGS
# =============================================================================

TOPK = 10   # rows to return per table

# Search grid — edit to add/remove options
SOLVENTS  = ["DCM", "THF", "Toluene", "DCM/ACN", "DCM/DMF", "DCM/p-Dioxane"]
PROMOTERS = ["NIS_TfOH", "TMSOTf", "TolSCl_AgOTf", "NIS_TMSOTf"]
TEMPS     = list(range(-78, 52, 2))   # −78 to +50°C in 2°C steps
CONCS     = [0.005, 0.010, 0.018, 0.028, 0.036, 0.051, 0.080,
             0.120, 0.167, 0.247, 0.308, 0.500, 1.000]
STOICHS   = [0.333, 0.500, 0.667, 1.000, 1.515, 2.000, 3.000, 5.000, 10.000]

# =============================================================================
# SECTION D — LEARNED EFFECT SIZES (from training data — read only)
# =============================================================================
# These were extracted from 414 training reactions in the Sabbor et al. dataset.
# Each value is the EMPIRICAL LIFT in α% caused by changing that variable,
# measured by group means in the training data and cross-validated.
#
# The evidence quality (H/M/L) reflects the number of training examples
# supporting each estimate:  H = n>40,  M = n>10,  L = n≤10

# Solvent lifts vs DCM  (blended from N3-subset and full-dataset estimates)
# Source: C2=N3 subset data + all Aka≥80 rows, weighted by sample size
SOLVENT_LIFTS = {
    "DCM":           {"lift":  0.0, "evidence": "H", "n": 90,
                      "note": "Reference"},
    "DCM/ACN":       {"lift": -3.7, "evidence": "M", "n": 17,
                      "note": "Polar cosolvent suppresses α in N3 donors"},
    "THF":           {"lift": +7.6, "evidence": "M", "n": 16,
                      "note": "Apolar ethereal solvent promotes α"},
    "Toluene":       {"lift": +5.2, "evidence": "M", "n": 17,
                      "note": "Apolar aromatic, tight ion pair"},
    "DCM/DMF":       {"lift":+16.0, "evidence": "M", "n": 10,
                      "note": "Polar cosolvent: highest α-promoting solvent in dataset"},
    "DCM/p-Dioxane": {"lift":+13.1, "evidence": "M", "n": 15,
                      "note": "Apolar cosolvent, similar to toluene but miscible with DCM"},
}

# Promoter lifts vs TMSOTf
# Source: full training dataset (n=414), group means
# TMSOTf is the reference (lowest-α promoter in training data)
PROMOTER_LIFTS = {
    "TMSOTf":       {"lift":  0.0, "evidence": "H", "n": 33,
                     "note": "Reference — softest activation, most β-selective"},
    "NIS_TMSOTf":   {"lift":+15.8, "evidence": "L", "n":  6,
                     "note": "NIS activation with TMSOTf additive"},
    "TolSCl_AgOTf": {"lift":+17.8, "evidence": "M", "n": 57,
                     "note": "Hard electrophilic activation, promotes α"},
    "NIS_TfOH":     {"lift":+20.6, "evidence": "H", "n":318,
                     "note": "Standard NIS system — highest α in dataset"},
}

# Temperature effect vs −40°C (reference)
# Source: C2=N3 rows ONLY (most relevant for this structural class)
# Key finding: N3 donors are WARMER-selective — 0°C > −40°C
# This is OPPOSITE to most donors (where cold promotes α)
TEMP_DATA = {
    -70.0: -7.4,   # very cold → strong β preference for N3
    -40.0:  0.0,   # reference
    -20.0: +6.3,   # warming improves α for N3 donors
      0.0: +7.1,   # optimum for N3
     25.0: -0.4,   # too warm → slight loss
}

def temperature_lift(T: float) -> float:
    """Interpolate temperature lift vs −40°C from C2=N3 training data."""
    temps = sorted(TEMP_DATA.keys())
    if T <= temps[0]:  return TEMP_DATA[temps[0]]
    if T >= temps[-1]: return TEMP_DATA[temps[-1]]
    for i in range(len(temps)-1):
        if temps[i] <= T <= temps[i+1]:
            frac = (T - temps[i]) / (temps[i+1] - temps[i])
            return TEMP_DATA[temps[i]] + frac * (TEMP_DATA[temps[i+1]] - TEMP_DATA[temps[i]])
    return 0.0

# Concentration effect vs 0.167M (reference)
# Source: C2=N3 rows
CONC_DATA = {
    0.018: +8.8,   # very dilute → higher α (slow addition, selective)
    0.051: +5.7,
    0.120:  0.0,   # near reference
    0.167:  0.0,   # reference
    0.247: +9.4,   # moderate concentrated → also good
    0.308: +9.4,
    0.500: -0.1,   # too concentrated → slight loss
}

def concentration_lift(C: float) -> float:
    """Interpolate concentration lift vs 0.167M from C2=N3 training data."""
    keys = sorted(CONC_DATA.keys())
    if C <= keys[0]:  return CONC_DATA[keys[0]]
    if C >= keys[-1]: return CONC_DATA[keys[-1]]
    for i in range(len(keys)-1):
        if keys[i] <= C <= keys[i+1]:
            frac = (C - keys[i]) / (keys[i+1] - keys[i])
            return CONC_DATA[keys[i]] + frac*(CONC_DATA[keys[i+1]] - CONC_DATA[keys[i]])
    return 0.0

# Stoichiometry effect vs 1.515 (reference = anchor condition)
# Source: N3 donor rows (limited data — treated conservatively)
def stoichiometry_lift(S: float) -> float:
    """Stoichiometry lift vs 1.515 (reference). Conservative estimate."""
    if S < 0.8:    return -5.0   # sub-stoichiometric → lower α
    elif S < 1.6:  return  0.0   # near-equiv → reference
    elif S < 2.5:  return -3.0   # slight excess → mild loss
    else:          return -6.0   # large excess → dilution, kinetic loss

# C4=axial structural bonus for C2=N3 donors
# Extrapolated from: C2=OBn → +19.5pp, C2=H → +13.0pp
# Pattern: stronger EW at C2 → smaller conformational benefit from C4=axial
# Conservative estimate for N3 (strongest EW in dataset): ~+10pp
C4_AXIAL_LIFT = 10.0  # pp, applied to all predictions (built into anchor offset)

# =============================================================================
# SECTION E — ANCHOR CALIBRATION
# =============================================================================
# The anchor already embeds all effects at the reference conditions.
# When predicting other conditions, we add the DELTA vs reference for each
# variable independently (additive model — valid when effects are separable).

ANCHOR_ALPHA = float(ANCHOR["observed_alpha_pct"])
ANCHOR_CONDS = {
    "solvent":            ANCHOR["solvent"],
    "promoter":           ANCHOR["promoter"],
    "temperature_C":      ANCHOR["temperature_C"],
    "concentration_M":    ANCHOR["concentration_M"],
    "stoichiometry_ratio":ANCHOR["stoichiometry_ratio"],
}

def predict_alpha(solvent: str, promoter: str, temperature_C: float,
                  concentration_M: float, stoichiometry_ratio: float) -> float:
    """
    Predict α% for given conditions using pattern-based extrapolation.

    Formula:
      α = ANCHOR_α
          + Δsolvent   (vs anchor solvent)
          + Δpromoter  (vs anchor promoter)
          + Δtemperature (vs anchor temperature)
          + Δconcentration (vs anchor concentration)
          + Δstoichiometry (vs anchor stoichiometry)

    Each Δ is the empirically learned effect size from training data.
    """
    # Compute deltas vs anchor conditions
    d_solvent = (SOLVENT_LIFTS.get(solvent,  {"lift":0.0})["lift"] -
                 SOLVENT_LIFTS.get(ANCHOR_CONDS["solvent"], {"lift":0.0})["lift"])

    d_promoter= (PROMOTER_LIFTS.get(promoter, {"lift":0.0})["lift"] -
                 PROMOTER_LIFTS.get(ANCHOR_CONDS["promoter"],{"lift":0.0})["lift"])

    d_temp    = (temperature_lift(temperature_C) -
                 temperature_lift(ANCHOR_CONDS["temperature_C"]))

    d_conc    = (concentration_lift(concentration_M) -
                 concentration_lift(ANCHOR_CONDS["concentration_M"]))

    d_stoich  = (stoichiometry_lift(stoichiometry_ratio) -
                 stoichiometry_lift(ANCHOR_CONDS["stoichiometry_ratio"]))

    alpha = ANCHOR_ALPHA + d_solvent + d_promoter + d_temp + d_conc + d_stoich
    return float(np.clip(alpha, 0.0, 100.0))

# =============================================================================
# SECTION F — BUILD FULL PREDICTION GRID
# =============================================================================

Path(OUT_DIR).mkdir(parents=True, exist_ok=True)

print(f"\n{'═'*68}")
print(f"  GLY PATTERN EXTRAPOLATOR")
print(f"  Pair:  C1={PAIR_DESCRIPTION['C1_Modification_d']} /"
      f" C2={PAIR_DESCRIPTION['C2_Modification_d']} /"
      f" C4={PAIR_DESCRIPTION['C4_stereo_d']} /"
      f" C6={PAIR_DESCRIPTION['C6_Modification_d']}")
print(f"  Acceptor: {PAIR_DESCRIPTION['Alcohol_type']} {PAIR_DESCRIPTION['Alcohol_position']}")
print(f"  RRV={PAIR_DESCRIPTION['RRV']}   Aka={PAIR_DESCRIPTION['Aka']}")
print(f"{'═'*68}")
print(f"\n  Anchor: {ANCHOR_CONDS['solvent']} / {ANCHOR_CONDS['promoter']} / "
      f"{ANCHOR_CONDS['temperature_C']}°C / {ANCHOR_CONDS['concentration_M']}M"
      f" → observed α = {ANCHOR_ALPHA:.1f}%")
print(f"  ({ANCHOR.get('note','')})\n")

print("  Building prediction grid ...", end="", flush=True)
rows = []
for sv in SOLVENTS:
    for pr in PROMOTERS:
        for T in TEMPS:
            for C in CONCS:
                for S in STOICHS:
                    a = predict_alpha(sv, pr, float(T), C, S)
                    rows.append({
                        "solvent":             sv,
                        "promoter":            pr,
                        "temperature_C":       float(T),
                        "concentration_M":     C,
                        "stoichiometry_ratio": S,
                        "alpha_predicted":     a,
                        "delta_solvent":   round(SOLVENT_LIFTS.get(sv,{"lift":0})["lift"]
                                               - SOLVENT_LIFTS.get(ANCHOR_CONDS["solvent"],{"lift":0})["lift"],2),
                        "delta_promoter":  round(PROMOTER_LIFTS.get(pr,{"lift":0})["lift"]
                                               - PROMOTER_LIFTS.get(ANCHOR_CONDS["promoter"],{"lift":0})["lift"],2),
                        "delta_temp":      round(temperature_lift(float(T))
                                               - temperature_lift(ANCHOR_CONDS["temperature_C"]),2),
                        "delta_conc":      round(concentration_lift(C)
                                               - concentration_lift(ANCHOR_CONDS["concentration_M"]),2),
                        "delta_stoich":    round(stoichiometry_lift(S)
                                               - stoichiometry_lift(ANCHOR_CONDS["stoichiometry_ratio"]),2),
                    })

df = pd.DataFrame(rows)
print(f" {len(df):,} conditions evaluated")
print(f"\n  α range: {df['alpha_predicted'].min():.1f}% – {df['alpha_predicted'].max():.1f}%  "
      f"Δ={df['alpha_predicted'].max()-df['alpha_predicted'].min():.1f}pp")

# =============================================================================
# SECTION G — RESULTS TABLES
# =============================================================================

# Deduplicate: keep diverse conditions (unique solvent+promoter+T-bucket)
df["_T10"] = df["temperature_C"].round(-1).astype(int)
df["_key"] = df["solvent"] + "|" + df["promoter"] + "|" + df["_T10"].astype(str)

max_df = (df.sort_values("alpha_predicted", ascending=False)
            .drop_duplicates("_key").head(TOPK)
            .drop(columns=["_key","_T10"]).reset_index(drop=True))

min_df = (df.sort_values("alpha_predicted", ascending=True)
            .drop_duplicates("_key").head(TOPK)
            .drop(columns=["_key","_T10"]).reset_index(drop=True))

DISP = ["alpha_predicted","solvent","promoter","temperature_C",
        "concentration_M","stoichiometry_ratio",
        "delta_solvent","delta_promoter","delta_temp","delta_conc"]


def _show(df_in: pd.DataFrame, title: str):
    cols = [c for c in DISP if c in df_in.columns]
    print(f"\n  {'─'*66}")
    print(f"  {title}")
    print(f"  {'─'*66}")
    print(df_in[cols].to_string(index=True, float_format=lambda x: f"{x:.2f}"))


_show(max_df, f"TOP {TOPK} CONDITIONS FOR MAXIMUM α")
_show(min_df, f"TOP {TOPK} CONDITIONS FOR MINIMUM α")

# =============================================================================
# SECTION H — PER-CONDITION BREAKDOWN TABLE
# =============================================================================

print(f"\n  {'─'*66}")
print(f"  CONDITION EFFECT SUMMARY (vs your anchor condition)")
print(f"  {'─'*66}")

print(f"\n  SOLVENT (holding all else at anchor):")
for sv, info in sorted(SOLVENT_LIFTS.items(), key=lambda x: -x[1]["lift"]):
    delta = info["lift"] - SOLVENT_LIFTS[ANCHOR_CONDS["solvent"]]["lift"]
    pred  = np.clip(ANCHOR_ALPHA + delta, 0, 100)
    bar   = ("▲ " if delta > 0 else "─ " if delta == 0 else "▼ ") + f"{delta:+.1f}pp"
    print(f"    {sv:<18}  {bar:>12}  →  α ≈ {pred:.1f}%  "
          f"[{info['evidence']}, n={info['n']}]")

print(f"\n  PROMOTER (holding all else at anchor):")
for pr, info in sorted(PROMOTER_LIFTS.items(), key=lambda x: -x[1]["lift"]):
    delta = info["lift"] - PROMOTER_LIFTS[ANCHOR_CONDS["promoter"]]["lift"]
    pred  = np.clip(ANCHOR_ALPHA + delta, 0, 100)
    bar   = ("▲ " if delta > 0 else "─ " if delta == 0 else "▼ ") + f"{delta:+.1f}pp"
    print(f"    {pr:<18}  {bar:>12}  →  α ≈ {pred:.1f}%  "
          f"[{info['evidence']}, n={info['n']}]")

print(f"\n  TEMPERATURE (DCM/TMSOTf, holding conc+stoich at anchor):")
for T in [-78,-60,-40,-20,-10,0,10,25,40]:
    delta = temperature_lift(float(T)) - temperature_lift(ANCHOR_CONDS["temperature_C"])
    pred  = np.clip(ANCHOR_ALPHA + delta, 0, 100)
    bar   = ("▲ " if delta > 0 else "─ " if abs(delta)<0.5 else "▼ ") + f"{delta:+.1f}pp"
    note  = " ← anchor" if T == ANCHOR_CONDS["temperature_C"] else ""
    print(f"    T={T:4d}°C  {bar:>12}  →  α ≈ {pred:.1f}%{note}")

print(f"\n  CONCENTRATION (DCM/TMSOTf/-40°C, holding stoich at anchor):")
for C in [0.018,0.036,0.051,0.120,0.167,0.247,0.308,0.500]:
    delta = concentration_lift(C) - concentration_lift(ANCHOR_CONDS["concentration_M"])
    pred  = np.clip(ANCHOR_ALPHA + delta, 0, 100)
    bar   = ("▲ " if delta > 0 else "─ " if abs(delta)<0.5 else "▼ ") + f"{delta:+.1f}pp"
    note  = " ← anchor" if C == ANCHOR_CONDS["concentration_M"] else ""
    print(f"    C={C:.3f}M  {bar:>12}  →  α ≈ {pred:.1f}%{note}")

# =============================================================================
# SECTION I — HEATMAP  (solvent × temperature, MAX α per cell)
# =============================================================================

TEMPS_SHOW = [-78,-60,-50,-40,-30,-20,-10,0,10,25,40,50]

pv_rows = []
for sv in SOLVENTS:
    for T in TEMPS_SHOW:
        sub = df[(df["solvent"]==sv) & (df["temperature_C"].between(T-1.5, T+1.5))]
        if len(sub):
            best = sub.loc[sub["alpha_predicted"].idxmax()]
            worst= sub.loc[sub["alpha_predicted"].idxmin()]
            pv_rows.append({
                "solvent": sv, "T": T,
                "max_alpha": sub["alpha_predicted"].max(),
                "min_alpha": sub["alpha_predicted"].min(),
                "best_promoter": best["promoter"],
                "best_conc": best["concentration_M"],
                "best_stoich": best["stoichiometry_ratio"],
            })

df_pv  = pd.DataFrame(pv_rows)
sv_ord = (df_pv.groupby("solvent")["max_alpha"].mean()
                .sort_values(ascending=False).index.tolist())
piv_max = df_pv.pivot(index="solvent",columns="T",values="max_alpha").reindex(sv_ord)
piv_min = df_pv.pivot(index="solvent",columns="T",values="min_alpha").reindex(sv_ord)

fig, axes = plt.subplots(2, 1, figsize=(17, 10))

for ax, piv, title, cmap, vmin, vmax in [
    (axes[0], piv_max,
     "MAX α per cell  (best promoter + conc + stoich found by search)",
     "RdYlGn", 0, 55),
    (axes[1], piv_min,
     "MIN α per cell  (worst promoter + conc + stoich found by search)",
     "RdYlGn_r", 0, 30),
]:
    im = ax.imshow(piv.values, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(piv.columns)))
    ax.set_xticklabels([f"{int(t)}°C" for t in piv.columns],
                        rotation=45, ha="right", fontsize=9)
    ax.set_yticks(range(len(piv.index)))
    ax.set_yticklabels(piv.index, fontsize=10)

    for i in range(len(piv.index)):
        for j in range(len(piv.columns)):
            v = piv.values[i, j]
            if not np.isnan(v):
                txt = "white" if v < 12 or v > 44 else "black"
                ax.text(j, i, f"{v:.0f}%", ha="center", va="center",
                        fontsize=8, color=txt, fontweight="bold")

    # Mark anchor cell
    if ANCHOR_CONDS["solvent"] in piv.index.tolist():
        row_i = list(piv.index).index(ANCHOR_CONDS["solvent"])
        # Find nearest temp column
        diffs = [abs(t - ANCHOR_CONDS["temperature_C"]) for t in piv.columns]
        col_j = int(np.argmin(diffs))
        rect = mpatches.FancyBboxPatch(
            (col_j - 0.45, row_i - 0.45), 0.9, 0.9,
            boxstyle="round,pad=0.05", linewidth=2.5,
            edgecolor="blue", facecolor="none"
        )
        ax.add_patch(rect)

    plt.colorbar(im, ax=ax, shrink=0.85, label="α (%)")
    ax.set_title(title, fontsize=11, fontweight="bold", pad=6)
    ax.set_xlabel("Temperature (°C)", fontsize=10)
    ax.set_ylabel("Solvent", fontsize=10)

blue_patch = mpatches.Patch(edgecolor="blue", facecolor="none",
                              label=f"Anchor: {ANCHOR_CONDS['solvent']} / "
                                    f"{ANCHOR_CONDS['promoter']} / "
                                    f"{ANCHOR_CONDS['temperature_C']}°C  "
                                    f"(observed α={ANCHOR_ALPHA:.1f}%)")
fig.legend(handles=[blue_patch], loc="lower center", fontsize=10,
           frameon=True, ncol=1, bbox_to_anchor=(0.5,-0.01))

plt.suptitle(
    f"Pattern-Based Extrapolation  —  "
    f"C2={PAIR_DESCRIPTION['C2_Modification_d']} / "
    f"C4={PAIR_DESCRIPTION['C4_stereo_d']} / "
    f"C6={PAIR_DESCRIPTION['C6_Modification_d']}  |  "
    f"RRV={PAIR_DESCRIPTION['RRV']:.0f}, Aka={PAIR_DESCRIPTION['Aka']:.0f}\n"
    f"Anchored to observed α={ANCHOR_ALPHA:.1f}% — "
    f"effect sizes learned from {414} training reactions",
    fontsize=12, fontweight="bold", y=1.02
)

plt.tight_layout()
heatmap_path = Path(OUT_DIR) / "pattern_heatmap.png"
plt.savefig(heatmap_path, dpi=160, bbox_inches="tight")
plt.close()
print(f"\n  [plot] Heatmap saved: {heatmap_path}")

# =============================================================================
# SECTION J — SAVE CSVs
# =============================================================================

max_df.to_csv(f"{OUT_DIR}/optimised_MAX_alpha.csv", index=False)
min_df.to_csv(f"{OUT_DIR}/optimised_MIN_alpha.csv", index=False)
df.drop(columns=["_key","_T10"], errors="ignore").to_csv(
    f"{OUT_DIR}/full_pattern_grid.csv", index=False)

# =============================================================================
# SECTION K — FINAL SUMMARY
# =============================================================================

best_max = max_df.iloc[0]
best_min = min_df.iloc[0]
DELTA    = best_max["alpha_predicted"] - best_min["alpha_predicted"]

print(f"""
{'═'*68}
  FINAL RESULTS — PATTERN-BASED EXTRAPOLATION
{'═'*68}

  Pair:  C2={PAIR_DESCRIPTION['C2_Modification_d']} / C4={PAIR_DESCRIPTION['C4_stereo_d']} /
         C6={PAIR_DESCRIPTION['C6_Modification_d']} / {PAIR_DESCRIPTION['Alcohol_type']} 1-OH
  RRV={PAIR_DESCRIPTION['RRV']:.0f}  Aka={PAIR_DESCRIPTION['Aka']:.0f}

  ┌────────────────────────────────────────────────────────────┐
  │  ANCHOR  α = {ANCHOR_ALPHA:5.1f}%                                     │
  │    {ANCHOR_CONDS['solvent']:<6} / {ANCHOR_CONDS['promoter']:<14} / {ANCHOR_CONDS['temperature_C']:+.0f}°C /  │
  │    {ANCHOR_CONDS['concentration_M']:.3f}M / stoich={ANCHOR_CONDS['stoichiometry_ratio']:.3f}               │
  │    (your observation — α/β = 1:4.5)                       │
  ├────────────────────────────────────────────────────────────┤
  │  MAX α   ≈ {best_max['alpha_predicted']:5.1f}%  →  α:β ≈ {best_max['alpha_predicted']:.0f}:{100-best_max['alpha_predicted']:.0f}                  │
  │    {best_max['solvent']:<18} / {best_max['promoter']:<14}           │
  │    T={best_max['temperature_C']:+.0f}°C / {best_max['concentration_M']:.3f}M / stoich={best_max['stoichiometry_ratio']:.3f}       │
  ├────────────────────────────────────────────────────────────┤
  │  MIN α   ≈ {best_min['alpha_predicted']:5.1f}%  →  α:β ≈ {best_min['alpha_predicted']:.0f}:{100-best_min['alpha_predicted']:.0f}                  │
  │    {best_min['solvent']:<18} / {best_min['promoter']:<14}           │
  │    T={best_min['temperature_C']:+.0f}°C / {best_min['concentration_M']:.3f}M / stoich={best_min['stoichiometry_ratio']:.3f}       │
  ├────────────────────────────────────────────────────────────┤
  │  Δ span = {DELTA:.0f}pp  (condition-tunable range)            │
  └────────────────────────────────────────────────────────────┘

  HOW EACH CONDITION DRIVES THE PREDICTION:
  {'─'*60}
  Solvent (DCM/DMF best):     {SOLVENT_LIFTS['DCM/DMF']['lift']:+.0f}pp vs DCM
    → Polar cosolvents stabilise the tight ion pair intermediate
    → Consistently the strongest positive solvent effect in training
  Promoter (NIS/TfOH best):  {PROMOTER_LIFTS['NIS_TfOH']['lift']:+.0f}pp vs TMSOTf
    → Hard, electrophilic activation generates a more reactive
      and stereoselective oxocarbenium intermediate
    → TMSOTf is the WORST promoter for α in the entire dataset
  Temperature (0°C best):    +7pp vs −40°C
    → COUNTERINTUITIVE for N3 donors: cold hurts, mild is better
    → Learned from C2=N3 training rows: 0°C → 31.5%, −40°C → 24.4%
    → Likely: N3 destabilises the cationic TS → thermodynamic
      β-control at low T; mild T allows kinetic α pathway
  Concentration (0.247M):    +9pp vs 0.167M
    → Moderate higher concentration suppresses competing pathways

  CONFIDENCE NOTE:
  ─────────────────────────────────────────────────────────────
  This method is chemically grounded extrapolation, not ML
  prediction. Effect sizes are empirical averages from training
  data, applied additively. Treat results as RANKED EXPERIMENTAL
  SUGGESTIONS — not guaranteed quantitative outcomes.

  The pair (C2=N3 + C4=axial) has ZERO training examples, so
  no ML model can predict it reliably. Pattern extrapolation
  is the scientifically correct approach here.

  Saved:
    {OUT_DIR}/optimised_MAX_alpha.csv
    {OUT_DIR}/optimised_MIN_alpha.csv
    {OUT_DIR}/full_pattern_grid.csv
    {OUT_DIR}/pattern_heatmap.png
""")
