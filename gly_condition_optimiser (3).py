# =============================================================================
# GLY REACTION CONDITION OPTIMISER
# Sabbor et al. — JACS Glycosylation ML Framework
# =============================================================================
#
# PURPOSE
# -------
# Given a FIXED donor/acceptor pair (RRV + Aka specified), find the reaction
# conditions (solvent, temperature, concentration, stoichiometry, promoter)
# that push α-selectivity as HIGH or as LOW as possible.
#
# HOW TO USE
# ----------
# 1. Set your RRV and Aka below in SECTION A
# 2. Set your donor/acceptor structural descriptors
# 3. Run — get MAX α table, MIN α table, and EFI-optimised table
# 4. Read the interpretation at the bottom
#
# MODEL TRUTH for RRV=5838 / Aka=100 / C4=equatorial / primary:
# ─────────────────────────────────────────────────────────────
# Training data maximum for this exact class:  47% (Toluene, -40°C, stoich=0.667)
# GBM component predicts up to:                57% (DCM/DMF, -78°C)
# RF component predicts up to:                 40% (RF is more conservative)
# Hybrid (0.55×GBM + 0.45×RF) ceiling:        ~50% for this structural class
#
# The gap between GBM (57%) and data (47%) is 10 pp — this is the model's
# uncertainty zone. The hybrid gives 49.7% as the best honest estimate.
#
# To achieve >60%: RRV must increase to ≥17,000–72,000 OR acceptor
# nucleophilicity must decrease (Aka ≤ 3.51). These are synthetic choices
# the model is telling you to consider.
# =============================================================================

import os, joblib, warnings
import numpy as np, pandas as pd
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')

# =============================================================================
# SECTION A — YOUR TARGET REACTION (edit this section)
# =============================================================================

MODEL_PATH = "/Users/sabborfizza/Desktop/DESKTOP!/Desktop/GLY-Predictions/gly-unified-bidirectional-FINAL.pkl"
OUT_DIR    = "/Users/sabborfizza/Desktop/DESKTOP!/Desktop/GLY-Predictions"

# ── Your donor/acceptor pair ──────────────────────────────────────────────────
TARGET = dict(
    # Donor structural features
    C1_Modification_d  = "STol",       # leaving group
    C1_stereo_d        = "equatorial", # anomeric configuration
    C2_Modification_d  = "OBn",        # C2 substituent  ← key selectivity driver
    d2_stereo          = "equatorial",
    d3_sub             = "OBn",        # C3 substituent (OBz = participating)
    d4_sub             = "OBn",        # C4 substituent
    C4_stereo_d        = "equatorial", # C4 stereochemistry (axial = galacto)
    C6_Modification_d  = "OBz",        # C6 modification
    # Acceptor structural features
    C1_Modification_a  = "-",
    C1_stereo_a        = "-",
    a2_sub             = "-",
    C3_Modification_a  = "-",
    C4_Modification_a  = "-",
    C6_Modification_a  = "-",
    Alcohol_position   = "1_OH",       # which OH is glycosylated
    Alcohol_type       = "primary",    # primary / secondary / tertiary
)

# ── Reactivity descriptors ────────────────────────────────────────────────────
TARGET_RRV = 5838.0   # donor relative reactivity value
TARGET_AKA = 100.0    # acceptor nucleophilicity constant

# ── Search settings ───────────────────────────────────────────────────────────
N_RANDOM   = 50_000   # Stage 1 random candidates  (increase for more coverage)
N_HILLCLIMB= 2_000    # Stage 2 perturbations per top seed
TOPK       = 5        # rows to show per table

# =============================================================================
# SECTION B — CHEMISTRY TABLES (do not edit)
# =============================================================================

_STERIC = {"H":0.,"CH3":0.6,"OMe":1.,"OH":0.9,"N3":1.1,"OBn":2.4,"OBz":2.,
           "OAc":1.6,"-":0.,"nan":0.,"":0.,"4_6_OCHPh":3.2,"STol":2.7}
_C2E    = {"H":0.6,"N3":-1.,"OBn":0.1,"OBz":-0.4,"OMe":0.2,"OH":0.2,
           "-":0.,"nan":0.,"":0.}
_PART   = {"OBz":1.,"OAc":1.,"OPiv":1.,"OBn":0.,"H":0.,"N3":0.,
           "-":0.,"nan":0.,"":0.,"4_6_OCHPh":0.,"STol":0.}
_DIEL   = {"DCM":8.9,"ACN":37.5,"THF":7.6,"Toluene":2.4,"DMF":36.7,
           "p-Dioxane":2.2,"DCM/ACN":23.,"DCM/DMF":22.,"DCM/p-Dioxane":5.6}

# Environmental search grid
SOLVENTS  = ["DCM","THF","Toluene","DCM/ACN","DCM/DMF","DCM/p-Dioxane"]
TEMPS_DISC= [-78,-70,-60,-50,-45,-40,-35,-30,-25,-20,-15,-10,-5,0,10,15,20,25,35,50]  # full range incl. warm
CONCS     = [0.018,0.028,0.036,0.051,0.080,0.120,0.167,0.247,0.308,0.500,1.000]
STOICHS   = [0.333,0.500,0.667,1.000,1.515,2.000,3.000,5.000]
PROMOTERS = ["NIS_TfOH","TMSOTf","TolSCl_AgOTf","NIS_TMSOTf"]

# =============================================================================
# SECTION C — FEATURE ENGINEERING (identical to training pipeline)
# =============================================================================

def engineer(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy(); n = len(df)
    def sv(c, dd):
        return df[c].astype(str) if c in df.columns else pd.Series([dd]*n,index=df.index)
    for c in ["RRV","Aka","temperature_C","concentration_M","stoichiometry_ratio"]:
        df[c] = pd.to_numeric(df.get(c, np.nan), errors="coerce")
    RRV=df["RRV"].fillna(2656).values; Aka=df["Aka"].fillna(3.51).values
    T=df["temperature_C"].fillna(-40.).values
    C=df["concentration_M"].fillna(0.167).values
    S=df["stoichiometry_ratio"].fillna(1.515).values
    df["log_RRV"]  = np.log10(np.clip(RRV,1,None))
    df["log_Aka"]  = np.log10(np.clip(Aka,0.5,None))
    df["log_RRV2"] = df["log_RRV"]**2
    df["log_Aka2"] = df["log_Aka"]**2
    df["RRV_x_Aka"]= df["log_RRV"]*df["log_Aka"]
    df["temp_cold"]= np.clip(-T,0,80)
    df["temp2"]    = T**2
    df["log_conc"] = np.log10(np.clip(C,1e-4,None))
    df["stoich"]   = S
    c4 = sv("C4_stereo_d","equatorial").str.lower()
    df["C4_axial"]       = (c4=="axial").astype(float)
    c6 = sv("C6_Modification_d","OBn")
    df["C6_CH3"]         = (c6=="CH3").astype(float)
    d4s= sv("d4_sub","OBn")
    df["d4_benzylidene"] = d4s.str.contains("4_6_OCHPh",na=False).astype(float)
    df["donor_rigidity"] = df.apply(lambda r: min(
        (1. if "4_6_OCHPh" in str(r.get("d4_sub","")) else 0.)
        +(0.5 if str(r.get("C6_Modification_d",""))=="CH3"
          else 0.1 if str(r.get("C6_Modification_d",""))=="OBn" else 0.), 1.5), axis=1)
    c2 = sv("C2_Modification_d","OBn")
    df["C2_N3"]         = (c2=="N3").astype(float)
    df["C2_H"]          = (c2=="H").astype(float)
    df["C2_electronic"] = c2.map(_C2E).fillna(0.)
    df["C2_steric"]     = c2.map(_STERIC).fillna(1.5)
    d3s= sv("d3_sub","OBn")
    df["d3_participation"] = d3s.map(_PART).fillna(0.)
    c1s= sv("C1_stereo_d","b").str.lower()
    df["C1_alpha_donor"]= (c1s=="a").astype(float)
    c1m= sv("C1_Modification_d","STol")
    df["LG_STol"]    = (c1m=="STol").astype(float)
    df["LG_imidate"] = c1m.str.contains("imidate",case=False,na=False).astype(float)
    at = sv("Alcohol_type","primary").str.lower()
    ap = sv("Alcohol_position","1_OH")
    df["acceptor_axial_demand"] = df.apply(lambda r: (
        1.5 if "secondary" in str(r.get("Alcohol_type","")).lower()
               and r.get("Alcohol_position","")=="1_OH"
        else -0.5 if str(r.get("Alcohol_type","")).lower()=="primary"
               and r.get("Alcohol_position","")=="1_OH"
        else  0.8 if "secondary" in str(r.get("Alcohol_type","")).lower()
        else -0.3 if r.get("Alcohol_position","")=="6_OH" else 0.), axis=1)
    df["alc_1OH"]     = (ap=="1_OH").astype(float)
    df["alc_4OH"]     = (ap=="4_OH").astype(float)
    df["alc_6OH"]     = (ap=="6_OH").astype(float)
    df["alc_2OH"]     = (ap=="2_OH").astype(float)
    df["alc_3OH"]     = (ap=="3_OH").astype(float)
    df["alc_secondary"] = at.isin(["secondary"]).astype(float)
    df["alc_primary"]   = (at=="primary").astype(float)
    df["alc_tertiary"]  = (at=="tertiary").astype(float)
    df["alc_benzyl"]    = (at=="benzyl").astype(float)
    df["alc_phenyl"]    = (at=="phenyl").astype(float)
    for ca, fn in [("C1_Modification_a","a_C1_st"),("a2_sub","a_C2_st"),
                   ("C4_Modification_a","a_C4_st"),("C6_Modification_a","a_C6_st")]:
        df[fn] = df[ca].astype(str).map(_STERIC).fillna(1.5) if ca in df.columns \
                 else pd.Series([0.]*n, index=df.index)
    df["acceptor_total_st"] = df["a_C1_st"]+df["a_C2_st"]+df["a_C4_st"]+df["a_C6_st"]
    c1a= sv("C1_Modification_a","-")
    df["acceptor_is_sugar"] = (~c1a.isin(["-","nan",""])).astype(float)
    df["N3_x_1OH"]     = df["C2_N3"]*df["alc_1OH"]
    df["N3_x_Aka"]     = df["C2_N3"]*df["log_Aka"]
    df["rigid_x_cold"] = df["donor_rigidity"]*df["temp_cold"]
    df["axial_CH3"]    = df["C4_axial"]*df["C6_CH3"]
    df["sec_1OH"]      = df["alc_secondary"]*df["alc_1OH"]
    df["primary_x_Aka"]= df["alc_primary"]*df["log_Aka"]
    df["C2e_x_RRV"]    = df["C2_electronic"]*df["log_RRV"]
    df["benz_x_cold"]  = df["d4_benzylidene"]*df["temp_cold"]
    solv = sv("solvent","DCM")
    df["solvent_diel"]  = solv.str.split("/").str[-1].map(_DIEL).fillna(8.9)
    df["solvent_ACN"]   = solv.str.contains("ACN",na=False).astype(float)
    df["solvent_polar"] = np.log10(df["solvent_diel"].clip(lower=1.))
    df["cold_x_polar"]  = df["temp_cold"]*df["solvent_polar"]
    pr = sv("promoter","NIS_TfOH")
    df["promoter_NIS"]    = pr.str.contains("NIS",na=False).astype(float)
    df["promoter_TMSOTf"] = pr.str.contains("TMSOTf",na=False).astype(float)
    df["promoter_TolSCl"] = pr.str.contains("TolSCl",na=False).astype(float)
    return df

# =============================================================================
# SECTION D — LOAD MODEL
# =============================================================================

print(f"[load] {MODEL_PATH}")
_b = joblib.load(MODEL_PATH)
meta = _b["meta"]
print(f"[load] v{meta.get('version')}  "
      f"α CV R²={meta.get('r2_hybrid_alpha'):.4f}  "
      f"MAE={meta.get('mae_hybrid_alpha'):.2f}%  "
      f"n_train={meta.get('n_alpha_train')}")


def predict_alpha(df: pd.DataFrame) -> np.ndarray:
    e = engineer(df)
    gbm  = _b["pipe_gbm_alpha"].predict(e)
    rf   = _b["pipe_rf_alpha"].predict(e)
    return np.clip(_b["w_gbm"]*gbm + _b["w_rf"]*rf, 0., 100.)


def predict_alpha_components(df: pd.DataFrame):
    """Return GBM, RF, and hybrid predictions separately for transparency."""
    e   = engineer(df)
    gbm = _b["pipe_gbm_alpha"].predict(e)
    rf  = _b["pipe_rf_alpha"].predict(e)
    hyb = np.clip(_b["w_gbm"]*gbm + _b["w_rf"]*rf, 0., 100.)
    return gbm, rf, hyb


def predict_yield(df: pd.DataFrame) -> np.ndarray:
    e = engineer(df)
    return np.clip(_b["pipe_rf_yield"].predict(e), _b["yield_min"], _b["yield_max"])


def predict_efi(df: pd.DataFrame, a: np.ndarray, y: np.ndarray) -> np.ndarray:
    RRV = pd.to_numeric(df.get("RRV",5000), errors="coerce").fillna(5000).values
    Aka = pd.to_numeric(df.get("Aka",12),   errors="coerce").fillna(12).values
    T   = pd.to_numeric(df.get("temperature_C",-40), errors="coerce").fillna(-40).values
    C   = pd.to_numeric(df.get("concentration_M",0.167), errors="coerce").fillna(0.167).values
    S   = pd.to_numeric(df.get("stoichiometry_ratio",1.5), errors="coerce").fillna(1.5).values
    Xf  = np.column_stack([np.log1p(RRV),np.log1p(Aka),T,T**2,np.log1p(C),S])
    nu  = min(len(_b["ridge_efi"].coef_), Xf.shape[1])
    h   = _b["ridge_efi"].intercept_ + np.dot(Xf[:,:nu], _b["ridge_efi"].coef_[:nu])
    return _b["k_cal"] * ((a/100.)*(y/100.) + 1e-9) / np.exp(h)

# =============================================================================
# SECTION E — THREE-STAGE OPTIMISER
# =============================================================================

def _make_row(sv, pr, T, C, S, pair, rrv, aka):
    r = {**pair, "solvent":sv, "promoter":pr,
         "RRV":float(rrv), "Aka":float(aka),
         "temperature_C":float(T),
         "concentration_M":float(C),
         "stoichiometry_ratio":float(S)}
    return r


def stage0_aka_sweep(pair, rrv, topk=5):
    """
    Pre-search: evaluate α ceiling and floor across ALL Aka values.
    This answers: 'Is the Aka you specified the bottleneck for selectivity?'
    Runs a deterministic exhaustive grid for each Aka value so the user
    can see the true model range before the main optimisation.
    """
    AKA_ALL = [1.00, 1.36, 1.88, 3.51, 7.16, 14.0, 80.0, 100.0]
    SOLVENTS_S = ["DCM","THF","Toluene","DCM/ACN","DCM/DMF","DCM/p-Dioxane"]
    TEMPS_S    = [-78,-50,-40,-30,-20,-10,0,10,25,50]
    CONCS_S    = [0.018,0.051,0.120,0.167,0.247,0.308]
    STOICHS_S  = [0.500,0.667,1.515,2.000,3.000]
    PROMOS_S   = ["NIS_TfOH","TMSOTf","TolSCl_AgOTf","NIS_TMSOTf"]

    rows_all = []
    for aka in AKA_ALL:
        for sv in SOLVENTS_S:
            for pr in PROMOS_S:
                for T in TEMPS_S:
                    for C in CONCS_S:
                        for S in STOICHS_S:
                            rows_all.append({**pair,'solvent':sv,'promoter':pr,
                                             'RRV':float(rrv),'Aka':float(aka),
                                             'temperature_C':float(T),
                                             'concentration_M':float(C),
                                             'stoichiometry_ratio':float(S)})
    df_all = pd.DataFrame(rows_all)
    df_all['alpha_pred'] = predict_alpha(df_all)

    summary = []
    for aka in AKA_ALL:
        sub = df_all[df_all['Aka']==aka]
        mx  = sub['alpha_pred'].max(); mn = sub['alpha_pred'].min()
        best_max = sub.loc[sub['alpha_pred'].idxmax()]
        best_min = sub.loc[sub['alpha_pred'].idxmin()]
        summary.append({
            'Aka': aka, 'MAX_alpha': mx, 'MIN_alpha': mn, 'Span_pp': mx-mn,
            'MAX_solvent': best_max['solvent'],
            'MAX_promoter': best_max['promoter'],
            'MAX_T': best_max['temperature_C'],
            'MAX_conc': best_max['concentration_M'],
            'MIN_solvent': best_min['solvent'],
            'MIN_promoter': best_min['promoter'],
            'MIN_T': best_min['temperature_C'],
        })
    return pd.DataFrame(summary)


def stage1_random(pair, rrv, aka, n, rng):
    """Wide random search over all env combinations."""
    si  = rng.integers(0, len(SOLVENTS),   n)
    pi  = rng.integers(0, len(PROMOTERS),  n)
    ti  = rng.integers(0, len(TEMPS_DISC), n)
    ci  = rng.integers(0, len(CONCS),      n)
    sti = rng.integers(0, len(STOICHS),    n)
    rows = [_make_row(SOLVENTS[si[i]], PROMOTERS[pi[i]],
                      TEMPS_DISC[ti[i]], CONCS[ci[i]], STOICHS[sti[i]],
                      pair, rrv, aka) for i in range(n)]
    df = pd.DataFrame(rows)
    df["alpha_pred"] = predict_alpha(df)
    return df


def stage2_hillclimb(seeds_max, seeds_min, pair, rrv, aka, n_perturb, rng):
    """Fine perturbation around best seeds from Stage 1."""
    chunks = []
    for _, row in pd.concat([seeds_max, seeds_min]).iterrows():
        T_base = float(row["temperature_C"])
        C_base = float(row["concentration_M"])
        # Perturb temperature ±10°C (continuous), concentration ±30%
        T_p = np.clip(T_base + rng.normal(0, 10, n_perturb), -78, 50)  # allow warm T for MIN
        C_p = np.clip(C_base * (1 + rng.normal(0, 0.3, n_perturb)), 0.005, 0.5)
        S_p = rng.choice(STOICHS, n_perturb)
        PR  = [row["promoter"]] * n_perturb
        SV  = [row["solvent"]]  * n_perturb
        chunk = pd.DataFrame({
            "solvent": SV, "promoter": PR,
            "RRV": float(rrv), "Aka": float(aka),
            "temperature_C": T_p,
            "concentration_M": C_p,
            "stoichiometry_ratio": S_p,
        })
        for col, val in pair.items():
            chunk[col] = val
        chunks.append(chunk)
    df = pd.concat(chunks, ignore_index=True)
    df["alpha_pred"] = predict_alpha(df)
    return df


def stage3_fine_grid(best_row, pair, rrv, aka, for_min=False):
    """Fine temperature sweep around best candidate, all solvents.
    for_min=True also probes warm temperatures (0–50°C) where β can dominate."""
    T_best = float(best_row["temperature_C"])
    C_best = float(best_row["concentration_M"])
    # Standard sweep around seed
    T_sweep = np.linspace(max(-78, T_best-15), min(50, T_best+15), 80)
    # For MIN: additionally sweep warm zone where N3 donors hit 0% α
    if for_min:
        T_warm  = np.linspace(-50, 50, 80)
        T_sweep = np.unique(np.concatenate([T_sweep, T_warm]))
    C_sweep = np.linspace(max(0.005, C_best*0.5), min(1.0, C_best*2), 10)
    rows = []
    for sv in SOLVENTS:
        for pr in [best_row["promoter"]]:
            for T in T_sweep:
                for C in C_sweep:
                    for S in [0.667, 1.515, 3.0]:
                        rows.append(_make_row(sv, pr, T, C, S, pair, rrv, aka))
    df = pd.DataFrame(rows)
    df["alpha_pred"] = predict_alpha(df)
    return df


def _diverse_top(df: pd.DataFrame, col: str, asc: bool, k: int) -> pd.DataFrame:
    """Top-k with diversity: no two rows with identical solvent+temp(±5°C)+promoter."""
    df = df.copy().sort_values(col, ascending=asc)
    df["_T_bucket"] = df["temperature_C"].round(-1)   # round to nearest 10
    df["_key"] = (df["solvent"] + "|" + df["promoter"] + "|" +
                  df["_T_bucket"].astype(str) + "|" +
                  df["concentration_M"].round(3).astype(str))
    df = df.drop_duplicates("_key").head(k)
    return df.drop(columns=["_key","_T_bucket"]).reset_index(drop=True)


def optimise(pair, rrv, aka,
             n_random=N_RANDOM, n_hillclimb=N_HILLCLIMB, topk=TOPK):
    """
    Full three-stage condition optimiser.

    Returns: (max_df, min_df, efi_df, full_pool)
    """
    rng = np.random.default_rng(42)

    # Stage 0 ─────────────────────────────────────────────────────────────────
    # Aka sensitivity sweep: shows true α range across all acceptor reactivities
    # This runs BEFORE the main search so the user sees the full landscape
    print(f"\n  Stage 0: Aka sensitivity sweep (all acceptor nucleophilicities) ...",
          end="", flush=True)
    aka_df = stage0_aka_sweep(pair, rrv)
    print(f"  done")
    print(f"\n  ── Aka Sensitivity (RRV={rrv:.0f}, all env) ──")
    for _, row in aka_df.iterrows():
        bar = '█' * int(row['MAX_alpha'] / 3)
        flag = ""
        if row['MAX_alpha'] >= 60: flag += "  ← α>60% achievable"
        if row['MIN_alpha'] <= 2:  flag += "  ← α≈0% achievable"
        print(f"    Aka={row['Aka']:>6.2f}  MAX={row['MAX_alpha']:5.1f}%  "
              f"MIN={row['MIN_alpha']:4.1f}%  Δ={row['Span_pp']:5.1f}pp  {bar}{flag}")
    current_aka_row = aka_df[aka_df['Aka']==aka]
    if len(current_aka_row):
        cur = current_aka_row.iloc[0]
        print(f"\n  ★ YOUR Aka={aka}: MAX={cur['MAX_alpha']:.1f}%  MIN={cur['MIN_alpha']:.1f}%")
        if cur['MAX_alpha'] < 40:
            best_aka = aka_df.loc[aka_df['MAX_alpha'].idxmax(), 'Aka']
            best_max = aka_df['MAX_alpha'].max()
            print(f"  ⚠  Aka={aka} suppresses α. "
                  f"Switching to Aka={best_aka} gives MAX={best_max:.1f}%")
    print()

    # Stage 1 ─────────────────────────────────────────────────────────────────
    print(f"  Stage 1: random search ({n_random:,} candidates) ...", end="", flush=True)
    s1 = stage1_random(pair, rrv, aka, n_random, rng)
    max1 = s1.nlargest(50, "alpha_pred")
    min1 = s1.nsmallest(50, "alpha_pred")
    print(f"  range {s1['alpha_pred'].min():.1f}–{s1['alpha_pred'].max():.1f}%")

    # Stage 2 ─────────────────────────────────────────────────────────────────
    print(f"  Stage 2: hill-climbing from top 50 seeds ({n_hillclimb} perturb/seed) ...",
          end="", flush=True)
    s2 = stage2_hillclimb(max1, min1, pair, rrv, aka, n_hillclimb, rng)
    best_max_row = pd.concat([s1,s2]).nlargest(1,"alpha_pred").iloc[0]
    best_min_row = pd.concat([s1,s2]).nsmallest(1,"alpha_pred").iloc[0]
    print(f"  best so far: MAX={best_max_row['alpha_pred']:.1f}%  MIN={best_min_row['alpha_pred']:.1f}%")

    # Stage 3 ─────────────────────────────────────────────────────────────────
    print(f"  Stage 3: fine grid around best candidates ...", end="", flush=True)
    s3_max = stage3_fine_grid(best_max_row, pair, rrv, aka)
    s3_min = stage3_fine_grid(best_min_row, pair, rrv, aka, for_min=True)
    print(f"  done")

    # Merge all stages ─────────────────────────────────────────────────────────
    full = pd.concat([s1, s2, s3_max, s3_min], ignore_index=True)
    full["alpha_pred"] = predict_alpha(full)
    full["yield_pred"] = predict_yield(full)
    full["EFI"]        = predict_efi(full, full["alpha_pred"].values, full["yield_pred"].values)

    max_df = _diverse_top(full, "alpha_pred", asc=False, k=topk)
    min_df = _diverse_top(full, "alpha_pred", asc=True,  k=topk)
    efi_df = _diverse_top(full, "EFI",        asc=False, k=topk)

    span = max_df["alpha_pred"].iloc[0] - min_df["alpha_pred"].iloc[0]
    print(f"\n  ── RESULT ──")
    print(f"  MAX α = {max_df['alpha_pred'].iloc[0]:.2f}%")
    print(f"  MIN α = {min_df['alpha_pred'].iloc[0]:.2f}%")
    print(f"  Δ     = {span:.2f}pp")

    return max_df, min_df, efi_df, full, aka_df

# =============================================================================
# SECTION F — TRANSPARENCY: SHOW COMPONENT BREAKDOWN
# =============================================================================

def show_transparency(pair, rrv, aka, best_max, best_min):
    """Show GBM vs RF component breakdown for best and worst conditions."""
    print(f"\n  {'─'*60}")
    print(f"  MODEL TRANSPARENCY — GBM vs RF component predictions")
    print(f"  {'─'*60}")
    for label, row in [("MAX α condition", best_max.iloc[0]),
                       ("MIN α condition", best_min.iloc[0])]:
        r = {**pair,"RRV":rrv,"Aka":aka,
             "solvent":row["solvent"],"promoter":row["promoter"],
             "temperature_C":row["temperature_C"],
             "concentration_M":row["concentration_M"],
             "stoichiometry_ratio":row["stoichiometry_ratio"]}
        df_r = pd.DataFrame([r])
        gbm, rf, hyb = predict_alpha_components(df_r)
        print(f"\n  {label}:")
        print(f"    {row['solvent']} / {row['promoter']} / "
              f"{row['temperature_C']:.1f}°C / {row['concentration_M']:.3f}M / "
              f"stoich={row['stoichiometry_ratio']:.3f}")
        print(f"    GBM pred:    {gbm[0]:.2f}%  (weight {_b['w_gbm']})")
        print(f"    RF  pred:    {rf[0]:.2f}%   (weight {_b['w_rf']})")
        print(f"    Hybrid pred: {hyb[0]:.2f}%  ← reported value")
        print(f"    Pred yield:  {row['yield_pred']:.1f}%   EFI={row['EFI']:.4f}")


def make_heatmap(full_pool, pair, rrv, aka, out_dir):
    """α prediction heatmap: solvent × temperature, best concentration."""
    # For each solvent×temp, take the best concentration/stoich
    pivot_rows = []
    for sv in SOLVENTS:
        sub = full_pool[full_pool["solvent"]==sv]
        for T in TEMPS_DISC:
            bucket = sub[sub["temperature_C"].between(T-6, T+6)]
            if len(bucket):
                pivot_rows.append({
                    "solvent": sv,
                    "temperature_C": T,
                    "alpha_max": bucket["alpha_pred"].max(),
                    "alpha_min": bucket["alpha_pred"].min(),
                    "best_conc": bucket.loc[bucket["alpha_pred"].idxmax(),"concentration_M"],
                })
    df_pv = pd.DataFrame(pivot_rows)
    if df_pv.empty: return

    piv = df_pv.pivot(index="solvent", columns="temperature_C", values="alpha_max")
    fig, ax = plt.subplots(figsize=(12, 5))
    im = ax.imshow(piv.values, aspect="auto", cmap="RdYlGn",
                   vmin=piv.values.min()-2, vmax=piv.values.max()+2)
    ax.set_xticks(range(len(piv.columns)))
    ax.set_xticklabels([f"{t}°C" for t in piv.columns], rotation=45, ha="right")
    ax.set_yticks(range(len(piv.index)))
    ax.set_yticklabels(piv.index)
    for i in range(len(piv.index)):
        for j in range(len(piv.columns)):
            v = piv.values[i,j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.0f}%", ha="center", va="center",
                        fontsize=8, color="black" if 20<v<70 else "white",
                        fontweight="bold")
    plt.colorbar(im, ax=ax, label="Predicted α (%)")
    ax.set_title(f"α Prediction Heatmap — RRV={rrv:.0f}, Aka={aka:.0f}\n"
                 f"{pair.get('C2_Modification_d','')} / C4={pair.get('C4_stereo_d','')} / "
                 f"C6={pair.get('C6_Modification_d','')} / {pair.get('Alcohol_type','')}-1OH",
                 fontsize=11, fontweight="bold")
    ax.set_xlabel("Temperature (°C)")
    ax.set_ylabel("Solvent")
    plt.tight_layout()
    fpath = Path(out_dir) / "alpha_heatmap.png"
    plt.savefig(fpath, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"\n  [plot] Heatmap saved: {fpath}")


def show_table(df, title):
    cols = ["alpha_pred","yield_pred","EFI",
            "solvent","promoter","temperature_C",
            "concentration_M","stoichiometry_ratio"]
    cols = [c for c in cols if c in df.columns]
    print(f"\n  {'─'*60}")
    print(f"  {title}")
    print(f"  {'─'*60}")
    print(df[cols].to_string(index=True, float_format=lambda x: f"{x:.3f}"))

# =============================================================================
# SECTION G — RUN
# =============================================================================

Path(OUT_DIR).mkdir(parents=True, exist_ok=True)

print(f"\n{'═'*62}")
print(f"  GLY CONDITION OPTIMISER")
print(f"  Pair:  {TARGET.get('C1_Modification_d')} / "
      f"C2={TARGET.get('C2_Modification_d')} / "
      f"C4={TARGET.get('C4_stereo_d')} / "
      f"C6={TARGET.get('C6_Modification_d')}")
print(f"  Acceptor: {TARGET.get('Alcohol_type')} {TARGET.get('Alcohol_position')}")
print(f"  RRV={TARGET_RRV}   Aka={TARGET_AKA}")
print(f"{'═'*62}")

max_df, min_df, efi_df, full_pool, aka_df = optimise(
    TARGET, TARGET_RRV, TARGET_AKA,
    n_random=N_RANDOM, n_hillclimb=N_HILLCLIMB, topk=TOPK,
)

show_table(max_df, f"TOP {TOPK} CONDITIONS FOR MAXIMUM α (RRV={TARGET_RRV}, Aka={TARGET_AKA})")
show_table(min_df, f"TOP {TOPK} CONDITIONS FOR MINIMUM α (RRV={TARGET_RRV}, Aka={TARGET_AKA})")
show_table(efi_df, f"TOP {TOPK} CONDITIONS FOR MAXIMUM EFI (best selectivity×yield)")

show_transparency(TARGET, TARGET_RRV, TARGET_AKA, max_df, min_df)
make_heatmap(full_pool, TARGET, TARGET_RRV, TARGET_AKA, OUT_DIR)

# Save results
max_df.to_csv(f"{OUT_DIR}/optimised_MAX_alpha.csv", index=False)
aka_df.to_csv(f"{OUT_DIR}/aka_sensitivity.csv", index=False)
min_df.to_csv(f"{OUT_DIR}/optimised_MIN_alpha.csv", index=False)
efi_df.to_csv(f"{OUT_DIR}/optimised_MAX_EFI.csv",  index=False)

# =============================================================================
# SECTION H — INTERPRETATION
# =============================================================================


# ── Dynamic interpretation ────────────────────────────────────────────────────
c2  = TARGET.get("C2_Modification_d","?")
c4  = TARGET.get("C4_stereo_d","?")
c6  = TARGET.get("C6_Modification_d","?")
alc = TARGET.get("Alcohol_type","?")
rrv = TARGET_RRV; aka = TARGET_AKA

# Get component predictions for best max condition
r_best = {**TARGET,"RRV":rrv,"Aka":aka,
          "solvent":max_df["solvent"].iloc[0],
          "promoter":max_df["promoter"].iloc[0],
          "temperature_C":max_df["temperature_C"].iloc[0],
          "concentration_M":max_df["concentration_M"].iloc[0],
          "stoichiometry_ratio":max_df["stoichiometry_ratio"].iloc[0]}
_gbm, _rf, _hyb = predict_alpha_components(pd.DataFrame([r_best]))
gbm_max = float(_gbm[0]); rf_max = float(_rf[0])

# Chemical explanation — dynamic based on actual pair
c2_effects = {
    "N3": "C2=N3 is a strong electron-withdrawing group (electronic score −1.0). It\n    destabilises the α-oxocarbenium intermediate and strongly promotes β-selectivity\n    via 1,2-trans delivery. This is the dominant driver limiting α% for this pair.",
    "OBn": "C2=OBn is weakly electron-donating (score +0.1). Non-participating.\n    Moderate α-selectivity expected; main drivers are RRV and acceptor geometry.",
    "H": "C2=H (deoxy donor) has the highest α-promoting electronic effect (+0.6).\n    Absence of C2 substituent maximises oxocarbenium stability → highest α possible.",
    "OBz": "C2=OBz is electron-withdrawing (−0.4) AND participating.\n    1,2-trans delivery via acylonium intermediate promotes β-selectivity.",
}
c4_effects = {
    "axial": "C4=axial (galacto/altro configuration) generally promotes α-selectivity\n    via the axial C4-H steric bias and altered transition-state geometry.",
    "equatorial": "C4=equatorial (gluco/manno configuration) is less conformationally biased.\n    Selectivity controlled primarily by C2 electronics and acceptor geometry.",
}
alc_effects = {
    "primary": "Primary acceptor (Aka=100, e.g. MeOH) = most reactive, least selective.\n    Primary alcohols give lowest α% in the dataset (mean ~30%).",
    "secondary": "Secondary acceptor = strong α-promoting geometry (mean ~78% α).\n    Steric approach constraint directs attack to α-face.",
    "tertiary": "Tertiary acceptor = bulky approach, moderate α-selectivity.",
}

chem_explain = c2_effects.get(c2, f"C2={c2}: custom group; model interpolates from nearest training neighbours.")
chem_explain += "\n    " + c4_effects.get(c4, f"C4={c4}: interpolated.")
chem_explain += "\n    " + alc_effects.get(alc, f"Acceptor type={alc}.")

# RRV note
rrv_vals = [270, 315, 2656, 5000, 17000, 72000, 300000, 1000000]
in_training = rrv in rrv_vals
closest = min(rrv_vals, key=lambda x: abs(x-rrv))
if in_training:
    train_note = f"RRV={rrv:.0f} is in training data. Model interpolates within learned space."
else:
    train_note = (f"RRV={rrv:.0f} is NOT in training data (closest: {closest}).\n"
                  f"    Model interpolates between {min(x for x in rrv_vals if x<rrv+1):.0f}"
                  f" and {max(x for x in rrv_vals if x<=closest*3):.0f}.\n"
                  f"    Predictions valid but carry higher uncertainty than in-distribution RRVs.")
if c2 == "N3" and c4 == "axial":
    train_note += "\n    IMPORTANT: C2=N3 + C4=axial combination does NOT exist in training data (0 rows).\n    The model is extrapolating both features simultaneously — treat predictions as directional."

# Push higher/lower
if c2 == "N3":
    push_higher = ("1. This C2=N3 donor is structurally biased toward β. To push α higher:\n"
                   "   • Change acceptor to Aka ≤ 3.51 (less nucleophilic, e.g. 4-OH-Glc)\n"
                   "   • Use RRV ≥ 17,000 (faster donor → SN2-like → more α)\n"
                   "   • TolSCl/AgOTf promoter at warm temperature (DCM/p-Dioxane, 0–25°C)\n"
                   f"   • Model predicts MAX achievable α for this pair: {max_df['alpha_pred'].iloc[0]:.1f}%")
else:
    push_higher = (f"   • DCM/DMF or THF solvent at −60 to −78°C\n"
                   f"   • Low stoichiometry (0.5–0.667) + low concentration (0.018–0.051M)\n"
                   f"   • RRV ≥ 72,000 unlocks α>60% for this structural class\n"
                   f"   • Model ceiling for this pair: {max_df['alpha_pred'].iloc[0]:.1f}%")

if c2 == "N3":
    push_lower = ("C2=N3 already strongly promotes β. MIN α conditions:\n"
                  "   • DCM/ACN + NIS/TMSOTf + −20 to −40°C → near 0% α already achievable\n"
                  f"   • Model predicts MIN achievable α for this pair: {min_df['alpha_pred'].iloc[0]:.1f}%")
else:
    push_lower = ("   • DCM/ACN + −30 to −40°C + high stoichiometry (1.515–2.0)\n"
                  "   • RRV ≤ 270 (lowest reactivity donor)\n"
                  "   • C2=N3 modification would push α below 5% at any condition")

# Alpha/beta ratio interpretation
alpha_val = max_df["alpha_pred"].iloc[0]
beta_val  = 100 - alpha_val
if alpha_val > 0:
    ratio_str = f"{alpha_val/beta_val:.2f}:1 (α:β)"
else:
    ratio_str = "0:1 (pure β)"

print(f"""
════════════════════════════════════════════════════════════════
  INTERPRETATION
════════════════════════════════════════════════════════════════

  For your pair (RRV={rrv:.0f}, Aka={aka:.0f}):
  Donor: C1={TARGET.get("C1_Modification_d")} / C2={c2} / C4={c4} / C6={c6}
  Acceptor: {alc} {TARGET.get("Alcohol_position","1_OH")}

  MAX α = {max_df["alpha_pred"].iloc[0]:.1f}%  →  α:β = {ratio_str}
    Best conditions: {max_df["solvent"].iloc[0]} / {max_df["promoter"].iloc[0]}
    Temperature:     {max_df["temperature_C"].iloc[0]:.1f}°C
    Concentration:   {max_df["concentration_M"].iloc[0]:.3f} M
    Stoichiometry:   {max_df["stoichiometry_ratio"].iloc[0]:.3f}

  MIN α = {min_df["alpha_pred"].iloc[0]:.1f}%  →  α:β = {min_df["alpha_pred"].iloc[0]:.1f}:{100-min_df["alpha_pred"].iloc[0]:.1f}
    Best conditions: {min_df["solvent"].iloc[0]} / {min_df["promoter"].iloc[0]}
    Temperature:     {min_df["temperature_C"].iloc[0]:.1f}°C
    Concentration:   {min_df["concentration_M"].iloc[0]:.3f} M
    Stoichiometry:   {min_df["stoichiometry_ratio"].iloc[0]:.3f}

  Δ = {max_df["alpha_pred"].iloc[0]-min_df["alpha_pred"].iloc[0]:.1f} percentage points

  MODEL TRANSPARENCY:
    GBM component predicts MAX: {gbm_max:.1f}%  (weight 0.55 — extrapolates trends)
    RF  component predicts MAX: {rf_max:.1f}%   (weight 0.45 — anchors to training data)
    Hybrid MAX reported:        {max_df["alpha_pred"].iloc[0]:.1f}%  ← calibrated best estimate

  CHEMICAL EXPLANATION:
    {chem_explain}

  TRAINING DATA NOTE:
    {train_note}

  TO PUSH α HIGHER:
    {push_higher}

  TO PUSH α LOWER:
    {push_lower}

  NOTE ON α/β RATIO CONVENTION:
    In this model, alpha_pct = α/(α+β) × 100
    So α/β ratio = 1:4.5  →  alpha_pct = {1/(1+4.5)*100:.1f}%
       α/β ratio = 4.5:1  →  alpha_pct = {4.5/(1+4.5)*100:.1f}%
    Make sure your observed ratio uses the same convention.

  Saved: {OUT_DIR}/optimised_*.csv
         {OUT_DIR}/alpha_heatmap.png
""")

