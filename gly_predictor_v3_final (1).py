# =============================================================================
# GLY PREDICTOR v3 — Complete Production Script
# =============================================================================
# Models trained directly from: Gly-data y1.csv (α-selectivity, 0–100%)
#                                Gly-data y2.csv (yield, %)
# Out-of-sample: glyML_data_OutofSample.csv (α as 0–1 fraction → ×100)
#
# Key facts from data:
#   Y1: 246 labeled α rows, 5 RRV levels, 6 solvents, NIS_TfOH promoter only
#       α range 0–100%, mean ≈56%
#   Y2: 241 labeled yield rows, 7–97%, mean ≈65%
#   OOS: 168 rows, 4 new promoters incl. TolSCl_AgOTf/TMSOTf/NIS_TMSOTf
#        12 RRV levels (many unseen), α stored as 0–1 (×100 to get %)
#
#   Key α drivers found in EDA:
#     - C4_stereo=axial + C6_Mod=CH3  → mean α≈67%, max=100%
#     - C2_Mod=H + equatorial + OBn   → mean α≈78%, max=100%
#     - Solvent DCM/DMF or DCM/p-Dioxane → highest mean α
#     - RRV: higher RRV → higher α (72k: 72%, 1M: 74%)
#
#   CV performance: α R²=0.718, MAE=10.2% | yield R²=0.333, MAE=12.2%
#   OOS performance: α R²=0.541, MAE=16.6%
# =============================================================================

import os, re, numpy as np, pandas as pd, warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import cross_val_predict, KFold
from sklearn.metrics import r2_score, mean_absolute_error
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')

# ─────────────────────────────── CONFIG ──────────────────────────────────────
BASE_DIR = "/Users/sabborfizza/Desktop/DESKTOP!/Desktop/GLY-Predictions"
FILE_Y1  = f"{BASE_DIR}/Gly-data y1.csv"
FILE_Y2  = f"{BASE_DIR}/Gly-data y2.csv"
FILE_OOS = f"{BASE_DIR}/glyML_data_OutofSample.csv"   # optional, for evaluation
OUT_DIR  = BASE_DIR

# Fixed experimental parameters for the target substrate
FIXED = {"RRV": 5838.0, "Aka": 100.0}

# Pairs to optimize — structural fingerprint of your donor/acceptor
PAIRS_TO_OPTIMIZE = [
    {
        "C1_Modification_d": "STol",
        "C1_stereo_d":        "equatorial",
        "C2_Modification_d":  "OBn",
        "d2_stereo":          "equatorial",
        "d3_sub":             "OBn",
        "d4_sub":             "OBn",
        "C4_stereo_d":        "equatorial",
        "C6_Modification_d":  "OBz",        # NOTE: OBz extrapolated; use OBn for interpolation
        "C1_Modification_a":  "-",
        "C1_stereo_a":        "-",
        "a2_sub":             "-",
        "C3_Modification_a":  "-",
        "C4_Modification_a":  "-",
        "C6_Modification_a":  "-",
        "Alcohol_position":   "1_OH",
        "Alcohol_type":       "primary",
    },
]

# Optimisation knobs
RNG          = np.random.default_rng(42)
N_STAGE1     = 30_000     # wide random
N_STAGE2_TOP = 60         # seeds for hill-climb
N_STAGE2_PER = 300        # perturbations per seed
N_STAGE3     = 8_000      # fine grid
TOPK         = 5

# Temperature bounds
SOLVENTS  = ['DCM', 'THF', 'Toluene', 'DCM/ACN', 'DCM/DMF', 'DCM/p-Dioxane']
PROMOTERS = ['NIS_TfOH', 'IDCP']

# ─────────────────────────────── COLUMN MAPS ─────────────────────────────────
_Y1_RENAME = {
    'C1-Modification':   'C1_Modification_d', 'C1_stereo_donor': 'C1_stereo_d',
    'C2-Modification':   'C2_Modification_d', 'd_2_stereo':      'd2_stereo',
    'd_3_sub':           'd3_sub',            'd_4_sub':         'd4_sub',
    'C4_stereo_donor':   'C4_stereo_d',       'C6_Modification': 'C6_Modification_d',
    'C1_Modification-a': 'C1_Modification_a', 'C1_stereo_acceptor': 'C1_stereo_a',
    'a_2_sub':           'a2_sub',            'C4-Modification_a':  'C4_Modification_a',
    'C6-Modification_a': 'C6_Modification_a', 'Solvent':         'solvent',
    'Concentartion':     'concentration',     'Stoichiometery':  'stoichiometry',
    'temperature':       'temperature_raw',   'a-ratio':         'alpha_pct',
}

_Y2_RENAME = {
    'x1':'solvent','x2':'concentration','x3':'stoichiometry','x4':'promoter',
    'x5':'temperature_raw','x6':'C1_Modification_d','x7':'C1_stereo_d',
    'x8':'C2_Modification_d','x9':'d2_stereo','x10':'d3_sub','x11':'d4_sub',
    'x12':'C4_stereo_d','x13':'C6_Modification_d','x14':'RRV',
    'x15':'C1_Modification_a','x16':'C1_stereo_a','x17':'a2_sub',
    'x18':'C3_Modification_a','x19':'C4_Modification_a','x20':'C6_Modification_a',
    'x21':'Alcohol_position','x22':'Alcohol_type','x23':'Aka','y2':'yield_pct',
}

_OOS_RENAME = {
    'C1-Modification':   'C1_Modification_d', 'C1_stereo_donor': 'C1_stereo_d',
    'C2-Modification':   'C2_Modification_d', 'd_2_stereo':      'd2_stereo',
    'd_3_sub':           'd3_sub',            'd_4_sub':         'd4_sub',
    'C4_stereo_donor':   'C4_stereo_d',       'C6_Modification': 'C6_Modification_d',
    'C1_Modification-a': 'C1_Modification_a', 'C1_stereo_acceptor': 'C1_stereo_a',
    'a_2_sub':           'a2_sub',            'C4-Modification_a':  'C4_Modification_a',
    'C6-Modification_a': 'C6_Modification_a', 'Solvent':         'solvent',
    'Concentartion':     'concentration',     'Stoichiometery':  'stoichiometry',
    'a-ratio':           'alpha_raw',         'temperature':     'temperature_raw',
}

STRUCT_COLS = [
    'C1_Modification_d','C1_stereo_d','C2_Modification_d','d2_stereo',
    'd3_sub','d4_sub','C4_stereo_d','C6_Modification_d',
    'C1_Modification_a','C1_stereo_a','a2_sub',
    'C3_Modification_a','C4_Modification_a','C6_Modification_a',
    'Alcohol_position','Alcohol_type',
]
ENV_CAT_COLS = ['solvent', 'promoter']
BASE_NUM     = ['RRV','Aka','temperature_C','concentration_M','stoichiometry_ratio']

# ─────────────────────────────── PARSERS ─────────────────────────────────────
def _parse_temp(x):
    if pd.isna(x): return np.nan
    s = str(x).replace('℃','').replace('°C','').replace('C','').strip()
    m = re.search(r'(-?\d+(?:\.\d+)?)', s)
    return float(m.group(1)) if m else np.nan

def _parse_conc(x):
    if pd.isna(x): return np.nan
    s = str(x).upper().replace('M','').strip()
    try: return float(s)
    except: return np.nan

def _parse_stoich(x):
    if pd.isna(x): return np.nan
    s = str(x).strip()
    if ':' in s:
        a, b = s.split(':')[:2]
        try: return float(a) / float(b)
        except: return np.nan
    try: return float(s)
    except: return np.nan

def _load_and_clean(path: str, rename_map: dict, skip_header: bool,
                    target_col: str, target_scale: float = 1.0) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    df = pd.read_csv(path)
    if skip_header:
        df = df.iloc[1:].reset_index(drop=True)
    df.rename(columns=rename_map, inplace=True)
    df['temperature_C']       = df.get('temperature_raw', pd.Series([np.nan]*len(df))).apply(_parse_temp)
    df['concentration_M']     = df.get('concentration',   pd.Series([np.nan]*len(df))).apply(_parse_conc)
    df['stoichiometry_ratio'] = df.get('stoichiometry',   pd.Series([np.nan]*len(df))).apply(_parse_stoich)
    df['RRV'] = pd.to_numeric(df.get('RRV', np.nan), errors='coerce')
    df['Aka'] = pd.to_numeric(df.get('Aka', np.nan), errors='coerce')
    if target_col in df.columns:
        df[target_col] = pd.to_numeric(df[target_col], errors='coerce') * target_scale
    # Normalise Alcohol_type case
    if 'Alcohol_type' in df.columns:
        df['Alcohol_type'] = df['Alcohol_type'].astype(str).str.lower()
    return df

# ─────────────────────────── FEATURE ENGINEERING ─────────────────────────────
def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds physics/chemistry-motivated features on top of raw columns.

    Key interactions:
      log_RRV × log_Aka  → reactivity ratio × acceptor activity
      temp_cold          → kinetic control (colder = tighter ion pair = higher α)
      C4_axial           → equatorial attack → axial = 1,2-cis favoured in some configs
      C6_CH3             → C6-deprotected donors show higher α in data
    """
    df = df.copy()
    for c in BASE_NUM:
        if c not in df.columns:
            df[c] = np.nan
        df[c] = pd.to_numeric(df[c], errors='coerce')

    df['log_RRV']    = np.log1p(df['RRV'].fillna(1.0))
    df['log_Aka']    = np.log1p(df['Aka'].fillna(1.0))
    df['RRV_x_Aka']  = df['log_RRV'] * df['log_Aka']
    df['log_RRV2']   = df['log_RRV'] ** 2
    df['log_Aka2']   = df['log_Aka'] ** 2
    t = df['temperature_C'].fillna(-40.0)
    df['temp_cold']  = np.clip(-t, 0.0, 80.0)    # 0 at 0°C → 78 at -78°C
    df['temp2']      = t ** 2
    df['log_conc']   = np.log1p(df['concentration_M'].fillna(0.167))
    df['stoich']     = df['stoichiometry_ratio'].fillna(1.515)
    # Binary stereo features (from EDA: these are the dominant split variables)
    df['C4_axial']   = (df['C4_stereo_d'].astype(str).str.lower() == 'axial').astype(float)
    df['C6_CH3']     = (df['C6_Modification_d'].astype(str).str.upper() == 'CH3').astype(float)
    df['C2_H']       = (df['C2_Modification_d'].astype(str).str.upper() == 'H').astype(float)
    df['C1_b']       = (df['C1_stereo_d'].astype(str).str.lower() == 'b').astype(float)
    # Interaction: C4_axial × C6_CH3 (both together is the strongest α signal)
    df['axial_CH3']  = df['C4_axial'] * df['C6_CH3']
    return df

ENG_NUM = BASE_NUM + [
    'log_RRV','log_Aka','RRV_x_Aka','log_RRV2','log_Aka2',
    'temp_cold','temp2','log_conc','stoich',
    'C4_axial','C6_CH3','C2_H','C1_b','axial_CH3',
]
ALL_CAT = STRUCT_COLS + ENV_CAT_COLS

def _make_pipeline_alpha(df: pd.DataFrame) -> Pipeline:
    """GBM pipeline for α-selectivity — handles regression with smooth gradients."""
    cat_p = [c for c in ALL_CAT if c in df.columns]
    num_p = [c for c in ENG_NUM   if c in df.columns]
    ct = ColumnTransformer([
        ('cat', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1), cat_p),
        ('num', StandardScaler(), num_p),
    ], remainder='drop')
    gbm = HistGradientBoostingRegressor(
        max_depth=5, learning_rate=0.05, max_iter=800,
        l2_regularization=1.0, min_samples_leaf=5,
        max_bins=64, random_state=42,
    )
    return Pipeline([('ct', ct), ('gbm', gbm)])


def _make_pipeline_yield(df: pd.DataFrame) -> Pipeline:
    """
    RandomForest pipeline for yield.

    RF chosen deliberately over GBM for yield because:
      1. RF predictions are bounded by [min, max] of training set by construction
         — GBM was extrapolating to 92% when Toluene max in training is 90%.
      2. RF gives free OOB score as a second validation metric.
      3. Yield has lower signal-to-noise than α (R²≈0.3); RF's variance averaging
         is more conservative and less likely to overfit noisy patterns.
    """
    cat_p = [c for c in ALL_CAT if c in df.columns]
    num_p = [c for c in ENG_NUM   if c in df.columns]
    ct = ColumnTransformer([
        ('cat', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1), cat_p),
        ('num', StandardScaler(), num_p),
    ], remainder='drop')
    rf = RandomForestRegressor(
        n_estimators=500, max_depth=8, min_samples_leaf=4,
        max_features=0.65, oob_score=True, random_state=42, n_jobs=-1,
    )
    return Pipeline([('ct', ct), ('rf', rf)])

# ─────────────────────────────── LOAD DATA ───────────────────────────────────
print("[data] Loading training data...")
df_y1 = _load_and_clean(FILE_Y1, _Y1_RENAME, skip_header=True,
                         target_col='alpha_pct', target_scale=1.0)
df_y2 = _load_and_clean(FILE_Y2, _Y2_RENAME, skip_header=False,
                         target_col='yield_pct', target_scale=1.0)

# OOS (optional — only used for evaluation diagnostics)
df_oos = None
if os.path.exists(FILE_OOS):
    df_oos = _load_and_clean(FILE_OOS, _OOS_RENAME, skip_header=True,
                              target_col='alpha_raw', target_scale=1.0)
    # OOS alpha is stored as 0–1 fraction
    df_oos['alpha_pct'] = pd.to_numeric(df_oos['alpha_raw'], errors='coerce') * 100.0

print(f"[data] Y1 (α):   {df_y1['alpha_pct'].notna().sum()} labeled rows, "
      f"α ∈ [{df_y1['alpha_pct'].min():.0f}, {df_y1['alpha_pct'].max():.0f}]%")
print(f"[data] Y2 (yield): {df_y2['yield_pct'].notna().sum()} labeled rows, "
      f"yield ∈ [{df_y2['yield_pct'].min():.0f}, {df_y2['yield_pct'].max():.0f}]%")
if df_oos is not None:
    print(f"[data] OOS:      {df_oos['alpha_pct'].notna().sum()} labeled rows, "
          f"α ∈ [{df_oos['alpha_pct'].min():.0f}, {df_oos['alpha_pct'].max():.0f}]%")

# ───────────────────────────── TRAIN MODELS ──────────────────────────────────
print("\n[model] Training α-selectivity model...")
df_a_e  = engineer(df_y1)
y_alpha = pd.to_numeric(df_y1['alpha_pct'], errors='coerce')
mask_a  = y_alpha.notna()
X_a, y_a = df_a_e[mask_a].reset_index(drop=True), y_alpha[mask_a].values

pipe_alpha = _make_pipeline_alpha(X_a)
cv10 = KFold(n_splits=10, shuffle=True, random_state=42)
loo_alpha   = cross_val_predict(pipe_alpha, X_a, y_a, cv=cv10)
r2_alpha    = r2_score(y_a, loo_alpha)
mae_alpha   = mean_absolute_error(y_a, loo_alpha)
print(f"[model] α  CV R²={r2_alpha:.3f}  MAE={mae_alpha:.2f}%  "
      f"pred span [{np.clip(loo_alpha,0,100).min():.0f}, {np.clip(loo_alpha,0,100).max():.0f}]%")
pipe_alpha.fit(X_a, y_a)

print("[model] Training yield model (RandomForest, bounded predictions)...")
df_y_e  = engineer(df_y2)
y_yield = pd.to_numeric(df_y2['yield_pct'], errors='coerce')
mask_y  = y_yield.notna()
X_y_raw = df_y_e[mask_y].reset_index(drop=True)
y_yf_raw = y_yield[mask_y].values

# FIX: Remove exact duplicate rows (16 found in Y2 data — repeated experimental blocks)
# Duplicates inflate apparent training size and bias leaves toward repeated conditions
_all_feat_cols = [c for c in ALL_CAT + ENG_NUM if c in X_y_raw.columns]
_dup_mask = X_y_raw.duplicated(subset=_all_feat_cols, keep='first')
X_y  = X_y_raw[~_dup_mask].reset_index(drop=True)
y_yf = y_yf_raw[~_dup_mask]
_n_removed = _dup_mask.sum()
if _n_removed > 0:
    print(f"[model] Removed {_n_removed} exact duplicate rows from Y2 ({len(X_y)} unique remain)")

# Store observed yield bounds for prediction capping (RF is bounded but record for transparency)
_yield_obs_min = float(y_yf.min())
_yield_obs_max = float(y_yf.max())

pipe_yield = _make_pipeline_yield(X_y)
loo_yield  = cross_val_predict(pipe_yield, X_y, y_yf, cv=cv10)
r2_yield   = r2_score(y_yf, loo_yield)
mae_yield  = mean_absolute_error(y_yf, loo_yield)
print(f"[model] yield CV R²={r2_yield:.3f}  MAE={mae_yield:.2f}%  "
      f"(observed: {_yield_obs_min:.0f}–{_yield_obs_max:.0f}%)")
pipe_yield.fit(X_y, y_yf)
_oob_r2 = pipe_yield.named_steps['rf'].oob_score_
print(f"[model] yield OOB R²={_oob_r2:.3f}  (RF out-of-bag, independent estimate)")

# ─────────────────── OOS EVALUATION (if file present) ────────────────────────
if df_oos is not None:
    oos_e    = engineer(df_oos)
    oos_pred = np.clip(pipe_alpha.predict(oos_e), 0, 100)
    oos_true = df_oos['alpha_pct'].values
    valid    = ~np.isnan(oos_true)
    r2_oos   = r2_score(oos_true[valid], oos_pred[valid])
    mae_oos  = mean_absolute_error(oos_true[valid], oos_pred[valid])
    print(f"[OOS]  α  R²={r2_oos:.3f}  MAE={mae_oos:.2f}%  "
          f"(n={valid.sum()}, new promoters/RRVs extrapolated)")

# ────────────────────────── PREDICTION API ───────────────────────────────────
def predict_alpha(df_in: pd.DataFrame) -> np.ndarray:
    """
    Predict α-selectivity for any input DataFrame.
    Works in-sample and out-of-sample.
    Input columns: all STRUCT_COLS + ENV_CAT_COLS + BASE_NUM (what you can provide)
    Returns: array of α% (0–100)
    """
    df_e = engineer(df_in.copy())
    return np.clip(pipe_alpha.predict(df_e), 0.0, 100.0)


def predict_yield(df_in: pd.DataFrame) -> np.ndarray:
    """
    Predict yield% for any input DataFrame.
    Uses RandomForest — predictions are naturally bounded within training range.
    Hard-capped at [observed_min, observed_max] as an extra safety net.
    """
    df_e = engineer(df_in.copy())
    y = pipe_yield.predict(df_e)
    return np.clip(y, _yield_obs_min, _yield_obs_max)


def predict_single(conditions: Dict) -> Dict:
    """
    Predict α, yield, and EFI for a single set of conditions.

    Example:
        result = predict_single({
            "solvent": "DCM/DMF", "promoter": "NIS_TfOH",
            "temperature_C": -40.0, "concentration_M": 0.167,
            "stoichiometry_ratio": 1.515,
            "C1_Modification_d": "STol", "C4_stereo_d": "equatorial",
            "C6_Modification_d": "OBn",  "C2_Modification_d": "OBn",
            ...
        })
    """
    row = {**conditions}
    for k, v in FIXED.items():
        if k not in row: row[k] = v
    df = pd.DataFrame([row])
    a = float(predict_alpha(df)[0])
    y = float(predict_yield(df)[0])
    return {
        "alpha_pct": a, "yield_pct": y,
        "EFI": a / 100.0 * y / 100.0,
        "conditions": row,
    }

# ───────────────────── OPTIMISATION — 3-STAGE ────────────────────────────────
def _sample_env(n: int, solvent_pool: List[str], t_lo: float, t_hi: float,
                forced_promoter: Optional[str] = None) -> pd.DataFrame:
    sv = [solvent_pool[i] for i in RNG.integers(0, len(solvent_pool), n)]
    pr = [forced_promoter] * n if forced_promoter else \
         [PROMOTERS[i] for i in RNG.integers(0, len(PROMOTERS), n)]
    # Sample from observed ranges with some extrapolation latitude
    conc_vals   = [0.018, 0.036, 0.051, 0.167, 0.308]
    stoich_vals = [0.667, 1.515]
    rows = []
    for s, p in zip(sv, pr):
        rows.append({
            "solvent": s, "promoter": p,
            "RRV": FIXED["RRV"], "Aka": FIXED["Aka"],
            "temperature_C":       float(RNG.uniform(t_lo, t_hi)),
            "concentration_M":     float(RNG.choice(conc_vals)),
            "stoichiometry_ratio": float(RNG.choice(stoich_vals)),
        })
    return pd.DataFrame(rows)


def _hill_climb(seeds: pd.DataFrame, pair: Dict, mode: str,
                n_per: int, t_lo: float, t_hi: float) -> pd.DataFrame:
    """Local perturbation around top seeds."""
    chunks = []
    for _, row in seeds.iterrows():
        T0 = float(row["temperature_C"])
        # Perturb temperature ±10°C, keep concentration and stoich discrete
        T_p = np.clip(T0 + RNG.normal(0, 8, n_per), t_lo, t_hi)
        conc_choices   = [0.018, 0.036, 0.051, 0.167, 0.308]
        stoich_choices = [0.667, 1.515]
        c_p = RNG.choice(conc_choices, n_per)
        s_p = RNG.choice(stoich_choices, n_per)
        chunk = pd.DataFrame({
            "solvent": row["solvent"], "promoter": row["promoter"],
            "RRV": FIXED["RRV"],      "Aka": FIXED["Aka"],
            "temperature_C": T_p, "concentration_M": c_p,
            "stoichiometry_ratio": s_p,
        })
        for c, v in pair.items():
            chunk[c] = v
        chunks.append(chunk)
    return pd.concat(chunks, ignore_index=True)


def optimize_for_pair(pair: Dict, topk: int = TOPK) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    # Determine solvent pools for MAX vs MIN from EDA
    # MAX α: DCM/DMF, DCM/p-Dioxane, THF, Toluene, DCM — all, but esp. those two
    max_solvents = ['DCM/DMF', 'DCM/p-Dioxane', 'THF', 'Toluene', 'DCM', 'DCM/ACN']
    max_solvents = [s for s in max_solvents if s in SOLVENTS] or SOLVENTS
    # MIN α: DCM/ACN and DCM tend to give lower α
    min_solvents = ['DCM/ACN', 'DCM', 'DCM/DMF', 'THF', 'Toluene', 'DCM/p-Dioxane']
    min_solvents = [s for s in min_solvents if s in SOLVENTS] or SOLVENTS

    print(f"\n[opt] Stage 1 random search ({N_STAGE1:,} candidates)...")

    # ── MAX ──
    df1 = _sample_env(N_STAGE1, max_solvents, t_lo=-78.0, t_hi=25.0)
    for c, v in pair.items(): df1[c] = v
    df1['alpha_pred'] = predict_alpha(df1)
    top_seeds = df1.nlargest(N_STAGE2_TOP, 'alpha_pred')

    print(f"[opt] Stage 2 hill-climb (top {N_STAGE2_TOP} × {N_STAGE2_PER} perturbations)...")
    df2 = _hill_climb(top_seeds, pair, 'max', N_STAGE2_PER, -78.0, 25.0)
    df2['alpha_pred'] = predict_alpha(df2)
    best_seed = df2.nlargest(1, 'alpha_pred').iloc[0]

    print(f"[opt] Stage 3 fine grid around best (T={best_seed.temperature_C:.1f}°C)...")
    T0 = float(best_seed["temperature_C"])
    T_grid = np.linspace(max(T0 - 15, -78), min(T0 + 15, 25), 50)
    rows3 = []
    for sv in max_solvents:
        for T in T_grid:
            for c in [0.018, 0.036, 0.051, 0.167, 0.308]:
                for s in [0.667, 1.515]:
                    rows3.append({"solvent": sv, "promoter": "NIS_TfOH",
                                  "RRV": FIXED["RRV"], "Aka": FIXED["Aka"],
                                  "temperature_C": T, "concentration_M": c,
                                  "stoichiometry_ratio": s, **pair})
    df3 = pd.DataFrame(rows3)
    df3['alpha_pred'] = predict_alpha(df3)

    df_max = pd.concat([df1, df2, df3], ignore_index=True)
    df_max['alpha_pred'] = predict_alpha(df_max)
    df_max['yield_pred'] = predict_yield(df_max)
    df_max['EFI']        = df_max['alpha_pred'] / 100 * df_max['yield_pred'] / 100

    # ── MIN ──
    df1m = _sample_env(N_STAGE1, min_solvents, t_lo=-78.0, t_hi=25.0)
    for c, v in pair.items(): df1m[c] = v
    df1m['alpha_pred'] = predict_alpha(df1m)
    top_min = df1m.nsmallest(N_STAGE2_TOP, 'alpha_pred')

    df2m = _hill_climb(top_min, pair, 'min', N_STAGE2_PER, -78.0, 25.0)
    df2m['alpha_pred'] = predict_alpha(df2m)
    df_min = pd.concat([df1m, df2m], ignore_index=True)
    df_min['alpha_pred'] = predict_alpha(df_min)
    df_min['yield_pred'] = predict_yield(df_min)
    df_min['EFI']        = df_min['alpha_pred'] / 100 * df_min['yield_pred'] / 100

    best_max = df_max.nlargest(topk * 5, 'alpha_pred')
    # Deduplicate on (solvent, promoter, concentration_M, stoichiometry_ratio) + rounded T
    # to avoid reporting 5 rows that differ only by ±0.1°C but have identical predictions
    best_max['_T_round'] = best_max['temperature_C'].round(0)
    best_max = best_max.drop_duplicates(
        subset=['solvent','promoter','concentration_M','stoichiometry_ratio','_T_round','alpha_pred']
    ).head(topk).drop(columns=['_T_round']).reset_index(drop=True)

    worst_min = df_min.nsmallest(topk * 5, 'alpha_pred')
    worst_min['_T_round'] = worst_min['temperature_C'].round(0)
    worst_min = worst_min.drop_duplicates(
        subset=['solvent','promoter','concentration_M','stoichiometry_ratio','_T_round','alpha_pred']
    ).head(topk).drop(columns=['_T_round']).reset_index(drop=True)

    best_efi  = df_max.nlargest(topk * 5, 'EFI')
    best_efi['_T_round'] = best_efi['temperature_C'].round(0)
    best_efi = best_efi.drop_duplicates(
        subset=['solvent','promoter','concentration_M','stoichiometry_ratio','_T_round','EFI']
    ).head(topk).drop(columns=['_T_round']).reset_index(drop=True)

    spread = best_max['alpha_pred'].iloc[0] - worst_min['alpha_pred'].iloc[0]
    print(f"[opt] α spread: MIN={worst_min['alpha_pred'].iloc[0]:.1f}%  "
          f"MAX={best_max['alpha_pred'].iloc[0]:.1f}%  "
          f"Δ={spread:.1f}pp")

    return best_max, worst_min, best_efi

# ─────────────────────────── TREND PLOTS ────────────────────────────────────
def plot_model_performance(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)

    # α CV parity plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    ax = axes[0]
    ax.scatter(y_a, np.clip(loo_alpha, 0, 100), s=18, alpha=0.6, color='steelblue')
    ax.plot([0, 100], [0, 100], 'r--', lw=1.5, label='ideal')
    ax.set_xlabel('Observed α (%)'); ax.set_ylabel('10-fold CV Predicted α (%)')
    ax.set_title(f'α Model — CV Performance\nR²={r2_alpha:.3f}  MAE={mae_alpha:.2f}%')
    ax.legend(); ax.set_xlim(-5, 105); ax.set_ylim(-5, 105)

    # yield CV parity plot
    ax2 = axes[1]
    ax2.scatter(y_yf, np.clip(loo_yield, 0, 100), s=18, alpha=0.6, color='darkorange')
    ax2.plot([0, 100], [0, 100], 'r--', lw=1.5)
    ax2.set_xlabel('Observed yield (%)'); ax2.set_ylabel('10-fold CV Predicted yield (%)')
    ax2.set_title(f'Yield Model — CV Performance\nR²={r2_yield:.3f}  MAE={mae_yield:.2f}%')
    ax2.set_xlim(-5, 105); ax2.set_ylim(-5, 105)
    plt.tight_layout()
    plt.savefig(out_dir / 'model_cv_performance.png', dpi=160)
    plt.close()

    # OOS parity (if available)
    if df_oos is not None:
        plt.figure(figsize=(6, 5))
        vd = ~np.isnan(oos_true)
        plt.scatter(oos_true[vd], oos_pred[vd], s=18, alpha=0.6, color='green')
        plt.plot([0, 100], [0, 100], 'r--', lw=1.5)
        plt.xlabel('Observed α OOS (%)'); plt.ylabel('Predicted α (%)')
        plt.title(f'OOS Generalisation\nR²={r2_oos:.3f}  MAE={mae_oos:.2f}%')
        plt.xlim(-5, 105); plt.ylim(-5, 105)
        plt.tight_layout()
        plt.savefig(out_dir / 'oos_parity.png', dpi=160)
        plt.close()

    # Alpha distribution by key feature
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    df_plot = X_a.copy()  # X_a is already filtered to valid alpha rows
    df_plot['alpha'] = y_a

    feat_pairs = [
        ('solvent', 'α by Solvent'),
        ('C4_stereo_d', 'α by C4 Stereochemistry'),
        ('C6_Modification_d', 'α by C6 Modification'),
        ('C2_Modification_d', 'α by C2 Modification'),
        ('Alcohol_type', 'α by Alcohol Type'),
        ('Alcohol_position', 'α by Alcohol Position'),
    ]
    for ax, (col, title) in zip(axes.flat, feat_pairs):
        grp = df_plot.groupby(col)['alpha'].agg(['mean','std','count']).reset_index()
        grp = grp[grp['count'] >= 2].sort_values('mean', ascending=False)
        bars = ax.bar(range(len(grp)), grp['mean'], color='steelblue', alpha=0.8)
        ax.errorbar(range(len(grp)), grp['mean'], yerr=grp['std'].fillna(0),
                    fmt='none', color='black', capsize=4, linewidth=1.5)
        ax.set_xticks(range(len(grp)))
        ax.set_xticklabels(grp[col].astype(str), rotation=35, ha='right', fontsize=8)
        ax.set_ylabel('Mean α (%)'); ax.set_title(title); ax.set_ylim(0, 110)
        for bar, cnt in zip(bars, grp['count']):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                    f'n={cnt}', ha='center', fontsize=7)

    # Replace last with RRV plot
    ax_rrv = axes[1][2]
    ax_rrv.clear()
    df_plot['RRV_n'] = pd.to_numeric(X_a['RRV'], errors='coerce')
    rrv_grp = df_plot.groupby('RRV_n')['alpha'].agg(['mean','std','count']).reset_index()
    ax_rrv.errorbar(np.log10(rrv_grp['RRV_n']), rrv_grp['mean'], yerr=rrv_grp['std'].fillna(0),
                    fmt='o-', capsize=5, color='purple', linewidth=2, markersize=8)
    ax_rrv.set_xlabel('log₁₀(RRV)'); ax_rrv.set_ylabel('Mean α (%)'); ax_rrv.set_title('α by RRV')
    ax_rrv.set_ylim(0, 100)

    plt.tight_layout()
    plt.savefig(out_dir / 'alpha_by_features.png', dpi=160)
    plt.close()
    print(f"[plots] Saved to {out_dir}")

# ─────────────────────────────── RUN ─────────────────────────────────────────
Path(OUT_DIR).mkdir(parents=True, exist_ok=True)
plot_model_performance(Path(OUT_DIR))

DISP_COLS = ['alpha_pred','yield_pred','EFI','solvent','promoter',
             'temperature_C','concentration_M','stoichiometry_ratio','RRV','Aka']

all_best, all_worst, all_efi = [], [], []
for i, pair in enumerate(PAIRS_TO_OPTIMIZE, 1):
    best, worst, best_efi = optimize_for_pair(pair)

    def _show(df, label):
        cols = [c for c in DISP_COLS if c in df.columns]
        print(f"\n{'='*72}\n  Pair {i} — {label}\n{'='*72}")
        print(df[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    _show(best,     f"MAX α  (RRV={FIXED['RRV']}, Aka={FIXED['Aka']})")
    _show(worst,    f"MIN α  (RRV={FIXED['RRV']}, Aka={FIXED['Aka']})")
    _show(best_efi, f"MAX EFI (RRV={FIXED['RRV']}, Aka={FIXED['Aka']})")

    best['__which'] = f"pair{i}_max"; worst['__which'] = f"pair{i}_min"
    best_efi['__which'] = f"pair{i}_maxEFI"
    all_best.append(best); all_worst.append(worst); all_efi.append(best_efi)

if all_best:
    pd.concat(all_best,  ignore_index=True).to_csv(f"{OUT_DIR}/v3_MAX_alpha.csv",  index=False)
    pd.concat(all_worst, ignore_index=True).to_csv(f"{OUT_DIR}/v3_MIN_alpha.csv",  index=False)
    pd.concat(all_efi,   ignore_index=True).to_csv(f"{OUT_DIR}/v3_MAX_EFI.csv",    index=False)
    print(f"\n[ok] Results saved to {OUT_DIR}")

# ─────────────── EXAMPLE OUT-OF-SAMPLE PREDICTIONS ──────────────────────────
print("\n" + "="*72)
print("  EXAMPLE: Out-of-Sample Predictions for Novel Conditions")
print("="*72)
novel_cases = [
    {"label": "Your pair — DCM/DMF, -40°C, low conc",
     "conditions": {"solvent":"DCM/DMF","promoter":"NIS_TfOH","temperature_C":-40,
                    "concentration_M":0.036,"stoichiometry_ratio":1.515, **PAIRS_TO_OPTIMIZE[0]}},
    {"label": "Your pair — THF, -78°C (deep cold, OOS temp)",
     "conditions": {"solvent":"THF","promoter":"NIS_TfOH","temperature_C":-78,
                    "concentration_M":0.051,"stoichiometry_ratio":0.667, **PAIRS_TO_OPTIMIZE[0]}},
    {"label": "Your pair — DCM, high RRV=72000",
     "conditions": {"solvent":"DCM","promoter":"NIS_TfOH","temperature_C":-40,
                    "concentration_M":0.167,"stoichiometry_ratio":1.515,
                    "RRV":72000, "Aka":100, **PAIRS_TO_OPTIMIZE[0]}},
]
for case in novel_cases:
    r = predict_single(case["conditions"])
    print(f"\n  {case['label']}")
    print(f"    α = {r['alpha_pct']:.1f}%  |  yield = {r['yield_pct']:.1f}%  |  EFI = {r['EFI']:.4f}")

print(f"\n{'='*72}")
print(f"  MODEL SUMMARY")
print(f"{'='*72}")
print(f"  α   model: CV R²={r2_alpha:.3f}  CV MAE={mae_alpha:.2f}%  (n={len(y_a)}, GBM)")
print(f"  yield model: CV R²={r2_yield:.3f}  OOB R²={_oob_r2:.3f}  CV MAE={mae_yield:.2f}%  "
      f"(n={len(y_yf)}, RF, bounded [{_yield_obs_min:.0f}–{_yield_obs_max:.0f}]%)")
if df_oos is not None:
    print(f"  OOS α eval:  R²={r2_oos:.3f}   MAE={mae_oos:.2f}%  (n={(~np.isnan(oos_true)).sum()}, "
          f"new promoters+RRV extrapolated)")
print(f"  Training solvents: {SOLVENTS}")
print(f"  Training promoters: {PROMOTERS}")
print(f"  OOS note: TolSCl_AgOTf, TMSOTf, NIS_TMSOTf are extrapolated (not in Y1)")
print(f"  OOS note: RRV < 270 and > 1M are also extrapolated")
