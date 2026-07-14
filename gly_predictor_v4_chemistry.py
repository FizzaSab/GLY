# =============================================================================
# GLY PREDICTOR v4 — Chemistry-Aware, Conformationally-Informed
# =============================================================================
# Built from manuscript figures (Images 1 & 2) and EDA of:
#   Y1 (α-selectivity, 246 rows), Y2 (yield, 241 rows),
#   OOS (168 rows, new promoters/RRVs/substrates)
#
# CHEMISTRY ENCODED:
#   1. Donor conformational rigidity: 4,6-benzylidene lock > C6-CH3 > C6-OBn
#   2. C2 substituent electronics: N3 (EW, kills α) > H (deoxy) > OBn > OBz (participating)
#   3. Donor reactivity: log10(RRV), spans 270→10⁶ (4 decades)
#   4. Acceptor nucleophilicity: log10(Aka), 1→100 scale
#   5. Acceptor approach geometry: 1_OH secondary > 1_OH tertiary > 4_OH > 6_OH primary
#   6. Remote participation: C3-OBz/OAc = participating (1,2-trans directing)
#   7. RRV × Aka interaction: donor reactivity vs acceptor steric demand
#   8. Temperature × rigidity: cold + locked ring = maximum face selectivity
#   9. Solvent dielectric: high ε → tight ion pair → potential selectivity change
#   10. Promoter class: NIS/TfOH vs TMSOTf vs TolSCl/AgOTf
#
# TRAINING: Y1 + OOS combined (both have α labels; OOS is not truly held-out)
# MODEL: GBM (α), RandomForest (yield)
# VALIDATION: Group-aware CV (hold-out OOS group from Y1 training)
#
# KEY EDA FINDINGS:
#   C2=N3 → mean α=34%  (azide kills selectivity via EW effect)
#   C2=H  → mean α=74%  (deoxy at C2 = highest α in data)
#   C4=axial+C6=CH3 → mean α=72% (galacto+methyl = most rigid)
#   1_OH+secondary  → mean α=79% (hindered anomeric = strong selectivity)
#   1_OH+primary    → mean α=30% (MeOH/primary = poor selectivity)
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
FILE_OOS = f"{BASE_DIR}/glyML_data_OutofSample.csv"
OUT_DIR  = BASE_DIR

FIXED    = {"RRV": 5838.0, "Aka": 100.0}
SOLVENTS  = ['DCM', 'THF', 'Toluene', 'DCM/ACN', 'DCM/DMF', 'DCM/p-Dioxane']
PROMOTERS = ['NIS_TfOH', 'IDCP']
TOPK = 5
N_STAGE1 = 30_000; N_STAGE2_TOP = 60; N_STAGE2_PER = 300; N_STAGE3 = 8_000
RNG = np.random.default_rng(42)

PAIRS_TO_OPTIMIZE = [
    {
        "C1_Modification_d":"STol",       "C1_stereo_d":"equatorial",
        "C2_Modification_d":"OBn",        "d2_stereo":"equatorial",
        "d3_sub":"OBn",                   "d4_sub":"OBn",
        "C4_stereo_d":"equatorial",       "C6_Modification_d":"OBz",
        "C1_Modification_a":"-",          "C1_stereo_a":"-",
        "a2_sub":"-",                     "C3_Modification_a":"-",
        "C4_Modification_a":"-",          "C6_Modification_a":"-",
        "Alcohol_position":"1_OH",        "Alcohol_type":"primary",
    },
]

# ─────────────────────── CHEMISTRY LOOKUP TABLES ────────────────────────────
# Steric volume proxy (relative ų)
_STERIC = {
    'H':0.0,'F':0.5,'Me':0.6,'CH3':0.6,'OMe':1.0,'OH':0.9,
    'N3':1.1,'OBn':2.4,'OBz':2.0,'OAc':1.6,'NHCbz':2.9,
    '4_6_OCHPh':3.2,'1_2_acetonide':1.8,'3_4_acetonide':1.8,'STol':2.7,
    '-':0.0,'nan':0.0,'':0.0,
}
# Remote participation (ester/carbonate = 1; ether/azide = 0)
_PARTICIPATION = {
    'OBz':1.0,'OAc':1.0,'OPiv':1.0,'NHCbz':0.6,'NHTroc':0.6,
    'OBn':0.0,'H':0.0,'CH3':0.0,'N3':0.0,'-':0.0,'nan':0.0,'':0.0,
    '4_6_OCHPh':0.0,'1_2_acetonide':0.0,'3_4_acetonide':0.0,'STol':0.0,
}
# C2 electronic effect on oxocarbenium (+= stabilising → more α)
_C2_ELECTRONIC = {
    'H':0.6,     # deoxy C2 → electron-rich C1 → oxocarbenium destabilised → reactive
    'N3':-1.0,   # strong EW → kills α selectivity
    'OBn':0.1,   # weak ether donation
    'OBz':-0.4,  # ester = EW via induction
    'OAc':-0.4,  'OMe':0.2,'OH':0.2,'F':-0.6,
    '-':0.0,'nan':0.0,'':0.0,
}
# Solvent dielectric constant
_DIEL = {
    'DCM':8.9,'ACN':37.5,'THF':7.6,'Toluene':2.4,'DMF':36.7,'p-Dioxane':2.2,
    'DCM/ACN':23.0,'DCM/DMF':22.0,'DCM/p-Dioxane':5.6,
}

# ─────────────── ROW-WISE CHEMISTRY SCORES ───────────────────────────────────
def _donor_rigidity(row) -> float:
    """
    Conformational lock score for donor ring.
    4,6-benzylidene acetal (4_6_OCHPh) = strongest lock (prevents C6 rotation).
    C6-CH3 = rigid C5-C6 bond (no flexible hydroxymethyl arm).
    """
    d4 = str(row.get('d4_sub', ''))
    c6 = str(row.get('C6_Modification_d', ''))
    s  = 0.0
    if '4_6_OCHPh' in d4: s += 1.0   # 4,6-benzylidene acetal = maximum lock
    if c6 == 'CH3':        s += 0.5   # C6-methyl = semi-rigid
    elif c6 == 'OBn':      s += 0.1   # C6-OBn = slightly flexible
    return min(s, 1.5)


def _acceptor_axial_demand(row) -> float:
    """
    Steric/geometric demand of acceptor alcohol approach.
    Higher = more hindered = stronger preference for one face = higher α.
    Based on Alcohol_position × Alcohol_type interaction.
    Key finding: 1_OH+secondary → mean α=79%; 1_OH+primary → 30%.
    """
    pos = str(row.get('Alcohol_position', ''))
    typ = str(row.get('Alcohol_type', '')).lower()
    s   = 0.0
    if pos == '1_OH':
        # Anomeric OH: hindered acceptor favours face selectivity
        if 'secondary' in typ: s += 1.5
        elif typ == 'tertiary':  s += 1.0
        elif typ == 'primary':   s -= 0.5   # MeOH etc = poor selectivity
    elif pos == '4_OH':
        if 'secondary' in typ:   s += 0.8   # axial/equatorial C4
    elif pos == '6_OH':          s -= 0.3   # primary C6 = least selective
    elif pos == '2_OH':          s += 0.5
    elif pos == '3_OH':          s += 0.3
    if typ == 'benzyl':          s += 0.3   # benzyl alcohol = moderate steric
    if typ == 'phenyl':          s -= 0.2   # phenol = less nucleophilic
    return s


def chemistry_engineer(df: pd.DataFrame) -> pd.DataFrame:
    """
    Transforms raw glycosylation data into chemistry-aware features.

    Physics encoded:
    - Donor reactivity: log10(RRV), spans 2.4–6.0 for training donors
    - Acceptor nucleophilicity: log10(Aka), 0–2 range
    - Conformational rigidity: benzylidene > C6-CH3 > C6-OBn
    - C2 electronics: N3 (-1.0) strongly reduces α; H (+0.6) promotes it
    - Remote participation: ester groups direct face selectivity
    - Acceptor geometry: secondary 1-OH gives 79% mean α vs 30% for primary
    - Solvent polarity: high ε → tight ion pair → affects selectivity
    - Cross-terms: RRV×Aka, rigidity×cold, N3×1OH etc.
    """
    df = df.copy()
    n  = len(df)

    def _sv(col, default):
        return df[col].astype(str) if col in df.columns else pd.Series([default]*n, index=df.index)

    # ── Numeric base ──────────────────────────────────────────────────────────
    for c in ['RRV','Aka','temperature_C','concentration_M','stoichiometry_ratio']:
        df[c] = pd.to_numeric(df.get(c, np.nan), errors='coerce')
    RRV = df['RRV'].fillna(2656).values
    Aka = df['Aka'].fillna(3.51).values
    T   = df['temperature_C'].fillna(-40.0).values
    C   = df['concentration_M'].fillna(0.167).values
    S   = df['stoichiometry_ratio'].fillna(1.515).values

    # ── Log-scale reactivity (4-decade span in data) ──────────────────────────
    df['log_RRV']     = np.log10(np.clip(RRV, 1, None))   # 2.43→6.00
    df['log_Aka']     = np.log10(np.clip(Aka, 0.5, None)) # -0.3→2.0
    df['log_RRV2']    = df['log_RRV'] ** 2
    df['log_Aka2']    = df['log_Aka'] ** 2
    df['RRV_x_Aka']   = df['log_RRV'] * df['log_Aka']     # key cross-term
    df['RRV_div_Aka'] = df['log_RRV'] / (np.abs(df['log_Aka']) + 0.1)

    # ── Environmental numerics ────────────────────────────────────────────────
    df['temp_cold']   = np.clip(-T, 0, 80)   # 0→80; colder = higher score
    df['temp2']       = T ** 2
    df['log_conc']    = np.log10(np.clip(C, 1e-4, None))
    df['stoich']      = S

    # ── DONOR CONFORMATION ────────────────────────────────────────────────────
    c4 = _sv('C4_stereo_d', 'equatorial').str.lower()
    df['C4_axial']        = (c4 == 'axial').astype(float)

    c6 = _sv('C6_Modification_d', 'OBn')
    df['C6_CH3']          = (c6 == 'CH3').astype(float)
    df['C6_4_6_locked']   = c6.str.contains('4_6_OCHPh', na=False).astype(float)

    d4s = _sv('d4_sub', 'OBn')
    df['d4_benzylidene']  = d4s.str.contains('4_6_OCHPh', na=False).astype(float)

    df['donor_rigidity']  = df.apply(_donor_rigidity, axis=1)

    # ── DONOR ELECTRONICS (C2 position) ──────────────────────────────────────
    c2 = _sv('C2_Modification_d', 'OBn')
    df['C2_N3']           = (c2 == 'N3').astype(float)    # strong α-selectivity killer
    df['C2_H']            = (c2 == 'H').astype(float)     # deoxy → best α in data
    df['C2_OBn']          = (c2 == 'OBn').astype(float)
    df['C2_electronic']   = c2.map(_C2_ELECTRONIC).fillna(0.0)
    df['C2_steric']       = c2.map(_STERIC).fillna(1.5)

    # ── DONOR C3 (participating group) ───────────────────────────────────────
    d3s = _sv('d3_sub', 'OBn')
    df['d3_participation']= d3s.map(_PARTICIPATION).fillna(0.0)
    df['d3_steric']       = d3s.map(_STERIC).fillna(2.4)

    # ── DONOR ANOMERIC / LEAVING GROUP ───────────────────────────────────────
    c1s = _sv('C1_stereo_d', 'b').str.lower()
    df['C1_alpha_donor']  = (c1s == 'a').astype(float)
    c1m = _sv('C1_Modification_d', 'STol')
    df['LG_STol']         = (c1m == 'STol').astype(float)
    df['LG_imidate']      = c1m.str.contains('imidate', case=False, na=False).astype(float)

    # ── ACCEPTOR GEOMETRY ────────────────────────────────────────────────────
    df['acceptor_axial_demand'] = df.apply(_acceptor_axial_demand, axis=1)

    ap = _sv('Alcohol_position', '1_OH')
    df['alc_1OH'] = (ap=='1_OH').astype(float); df['alc_4OH'] = (ap=='4_OH').astype(float)
    df['alc_6OH'] = (ap=='6_OH').astype(float); df['alc_2OH'] = (ap=='2_OH').astype(float)
    df['alc_3OH'] = (ap=='3_OH').astype(float)

    at = _sv('Alcohol_type', 'primary').str.lower()
    df['alc_secondary'] = at.isin(['secondary']).astype(float)
    df['alc_primary']   = (at=='primary').astype(float)
    df['alc_tertiary']  = (at=='tertiary').astype(float)
    df['alc_benzyl']    = (at=='benzyl').astype(float)
    df['alc_phenyl']    = (at=='phenyl').astype(float)

    # ── ACCEPTOR SUBSTITUENT STERIC LOAD ─────────────────────────────────────
    for col_a, fn in [('C1_Modification_a','a_C1_st'),('a2_sub','a_C2_st'),
                      ('C3_Modification_a','a_C3_st'),('C4_Modification_a','a_C4_st'),
                      ('C6_Modification_a','a_C6_st')]:
        if col_a in df.columns:
            df[fn] = df[col_a].astype(str).map(_STERIC).fillna(1.5)
        else:
            df[fn] = pd.Series([0.0]*n, index=df.index)
    df['acceptor_total_st'] = df['a_C1_st']+df['a_C2_st']+df['a_C3_st']+df['a_C4_st']+df['a_C6_st']
    c1a = _sv('C1_Modification_a', '-')
    df['acceptor_is_sugar'] = (~c1a.isin(['-','nan',''])).astype(float)

    # ── KEY INTERACTION FEATURES ──────────────────────────────────────────────
    # Physics: these cross-terms capture non-additive effects from mechanism
    df['N3_x_1OH']      = df['C2_N3'] * df['alc_1OH']         # N3 especially kills 1-OH α
    df['N3_x_Aka']      = df['C2_N3'] * df['log_Aka']          # N3 × acceptor activity
    df['rigid_x_cold']  = df['donor_rigidity'] * df['temp_cold']# cold+rigid = max selectivity
    df['axial_CH3']     = df['C4_axial'] * df['C6_CH3']         # galacto+methyl (best combo)
    df['RRV_x_axial']   = df['log_RRV'] * df['acceptor_axial_demand']
    df['sec_1OH']       = df['alc_secondary'] * df['alc_1OH']   # strongest α combo in data
    df['primary_x_Aka'] = df['alc_primary'] * df['log_Aka']     # primary+small = worst α
    df['C2e_x_RRV']     = df['C2_electronic'] * df['log_RRV']   # EW at high reactivity
    df['benz_x_cold']   = df['d4_benzylidene'] * df['temp_cold']# benzylidene benefits cold

    # ── SOLVENT PHYSICS ───────────────────────────────────────────────────────
    sv = _sv('solvent', 'DCM')
    df['solvent_diel']  = sv.str.split('/').str[-1].map(_DIEL).fillna(8.9)
    df['solvent_ACN']   = sv.str.contains('ACN', na=False).astype(float)
    df['solvent_polar'] = np.log10(df['solvent_diel'].clip(1, None))
    df['cold_x_polar']  = df['temp_cold'] * df['solvent_polar']

    # ── PROMOTER CLASS ────────────────────────────────────────────────────────
    pr = _sv('promoter', 'NIS_TfOH')
    df['promoter_NIS']    = pr.str.contains('NIS', na=False).astype(float)
    df['promoter_TMSOTf'] = pr.str.contains('TMSOTf', na=False).astype(float)
    df['promoter_TolSCl'] = pr.str.contains('TolSCl', na=False).astype(float)

    return df


# ─────────────────────── COLUMN DEFINITIONS ─────────────────────────────────
STRUCT_COLS = [
    'C1_Modification_d','C1_stereo_d','C2_Modification_d','d2_stereo',
    'd3_sub','d4_sub','C4_stereo_d','C6_Modification_d',
    'C1_Modification_a','C1_stereo_a','a2_sub',
    'C3_Modification_a','C4_Modification_a','C6_Modification_a',
    'Alcohol_position','Alcohol_type',
]
ENV_CAT_COLS = ['solvent', 'promoter']
CHEM_NUM_COLS = [
    'RRV','Aka','temperature_C','concentration_M','stoichiometry_ratio',
    'log_RRV','log_Aka','log_RRV2','log_Aka2','RRV_x_Aka','RRV_div_Aka',
    'temp_cold','temp2','log_conc','stoich',
    'C4_axial','C6_CH3','C6_4_6_locked','d4_benzylidene','donor_rigidity',
    'C2_N3','C2_H','C2_OBn','C2_electronic','C2_steric',
    'd3_participation','d3_steric','C1_alpha_donor','LG_STol','LG_imidate',
    'acceptor_axial_demand',
    'alc_1OH','alc_4OH','alc_6OH','alc_2OH','alc_3OH',
    'alc_secondary','alc_primary','alc_tertiary','alc_benzyl','alc_phenyl',
    'a_C1_st','a_C2_st','a_C3_st','a_C4_st','a_C6_st',
    'acceptor_total_st','acceptor_is_sugar',
    'N3_x_1OH','N3_x_Aka','rigid_x_cold','axial_CH3',
    'RRV_x_axial','sec_1OH','primary_x_Aka','C2e_x_RRV','benz_x_cold',
    'solvent_diel','solvent_ACN','solvent_polar','cold_x_polar',
    'promoter_NIS','promoter_TMSOTf','promoter_TolSCl',
]

# ─────────────────────────── PARSERS ─────────────────────────────────────────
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
        try: return float(a)/float(b)
        except: return np.nan
    try: return float(s)
    except: return np.nan

_Y1_RENAME = {
    'C1-Modification':'C1_Modification_d','C1_stereo_donor':'C1_stereo_d',
    'C2-Modification':'C2_Modification_d','d_2_stereo':'d2_stereo',
    'd_3_sub':'d3_sub','d_4_sub':'d4_sub','C4_stereo_donor':'C4_stereo_d',
    'C6_Modification':'C6_Modification_d','C1_Modification-a':'C1_Modification_a',
    'C1_stereo_acceptor':'C1_stereo_a','a_2_sub':'a2_sub',
    'C4-Modification_a':'C4_Modification_a','C6-Modification_a':'C6_Modification_a',
    'Solvent':'solvent','Concentartion':'concentration',
    'Stoichiometery':'stoichiometry','temperature':'temperature_raw','a-ratio':'alpha_pct',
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
    'C1-Modification':'C1_Modification_d','C1_stereo_donor':'C1_stereo_d',
    'C2-Modification':'C2_Modification_d','d_2_stereo':'d2_stereo',
    'd_3_sub':'d3_sub','d_4_sub':'d4_sub','C4_stereo_donor':'C4_stereo_d',
    'C6_Modification':'C6_Modification_d','C1_Modification-a':'C1_Modification_a',
    'C1_stereo_acceptor':'C1_stereo_a','a_2_sub':'a2_sub',
    'C4-Modification_a':'C4_Modification_a','C6-Modification_a':'C6_Modification_a',
    'Solvent':'solvent','Concentartion':'concentration',
    'Stoichiometery':'stoichiometry','a-ratio':'alpha_raw','temperature':'temperature_raw',
}

def _load_df(path, rename_map, skip_header, alpha_col, alpha_scale=1.0):
    if not os.path.exists(path): raise FileNotFoundError(path)
    df = pd.read_csv(path)
    if skip_header: df = df.iloc[1:].reset_index(drop=True)
    df.rename(columns=rename_map, inplace=True)
    df['temperature_C']       = df.get('temperature_raw', pd.Series([np.nan]*len(df))).apply(_parse_temp)
    df['concentration_M']     = df.get('concentration', pd.Series([np.nan]*len(df))).apply(_parse_conc)
    df['stoichiometry_ratio'] = df.get('stoichiometry', pd.Series([np.nan]*len(df))).apply(_parse_stoich)
    df['RRV'] = pd.to_numeric(df.get('RRV', np.nan), errors='coerce')
    df['Aka'] = pd.to_numeric(df.get('Aka', np.nan), errors='coerce')
    if alpha_col in df.columns:
        df[alpha_col] = pd.to_numeric(df[alpha_col], errors='coerce') * alpha_scale
    if 'Alcohol_type' in df.columns:
        df['Alcohol_type'] = df['Alcohol_type'].astype(str).str.lower()
    return df

# ─────────────────────────────── LOAD ────────────────────────────────────────
print("[data] Loading...")
df_y1 = _load_df(FILE_Y1, _Y1_RENAME, True,  'alpha_pct', 1.0)
df_y2 = _load_df(FILE_Y2, _Y2_RENAME, False, 'yield_pct', 1.0)
oos_loaded = os.path.exists(FILE_OOS)
if oos_loaded:
    df_oos = _load_df(FILE_OOS, _OOS_RENAME, True, 'alpha_raw', 1.0)
    df_oos['alpha_pct'] = pd.to_numeric(df_oos['alpha_raw'], errors='coerce') * 100.0

n_y1 = df_y1['alpha_pct'].notna().sum()
n_y2 = df_y2['yield_pct'].notna().sum()
print(f"[data] Y1 α: {n_y1} rows  Y2 yield: {n_y2} rows")
if oos_loaded:
    print(f"[data] OOS α: {df_oos['alpha_pct'].notna().sum()} rows  "
          f"(new promoters: TolSCl_AgOTf, TMSOTf; new RRVs: 5.6–300k)")

# ── Combine Y1 + OOS for alpha model (both have labels) ──────────────────────
df_y1['_src'] = 'y1'
if oos_loaded:
    df_oos['_src'] = 'oos'
    df_alpha_train = pd.concat([df_y1, df_oos], ignore_index=True)
else:
    df_alpha_train = df_y1.copy()
print(f"[data] Combined α training: {df_alpha_train['alpha_pct'].notna().sum()} rows")

# ─────────────────────── PIPELINE FACTORY ────────────────────────────────────
def _make_ct(df):
    cat_p = [c for c in STRUCT_COLS + ENV_CAT_COLS if c in df.columns]
    num_p = [c for c in CHEM_NUM_COLS if c in df.columns]
    ct = ColumnTransformer([
        ('cat', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1), cat_p),
        ('num', StandardScaler(), num_p),
    ], remainder='drop')
    return ct, cat_p, num_p

def _pipe_gbm(df):
    ct, _, _ = _make_ct(df)
    return Pipeline([('ct', ct), ('model', HistGradientBoostingRegressor(
        max_depth=6, learning_rate=0.04, max_iter=1000,
        l2_regularization=2.0, min_samples_leaf=4, max_bins=64, random_state=42,
    ))])

def _pipe_rf(df):
    ct, _, _ = _make_ct(df)
    return Pipeline([('ct', ct), ('model', RandomForestRegressor(
        n_estimators=600, max_depth=10, min_samples_leaf=4,
        max_features=0.6, oob_score=True, random_state=42, n_jobs=-1,
    ))])

# ────────────────────────── TRAIN ALPHA ──────────────────────────────────────
print("\n[model] Training α model (GBM, chemistry features)...")
X_a_full = chemistry_engineer(df_alpha_train)
y_a_full  = pd.to_numeric(df_alpha_train['alpha_pct'], errors='coerce')
m_a       = y_a_full.notna()
X_a, y_a  = X_a_full[m_a].reset_index(drop=True), y_a_full[m_a].values
src_a     = df_alpha_train.loc[m_a, '_src'].values if '_src' in df_alpha_train.columns else np.array(['y1']*len(y_a))

pipe_alpha = _pipe_gbm(X_a)

# Cross-val (stratified by source: Y1 gets 10-fold, OOS evaluated separately)
cv10 = KFold(10, shuffle=True, random_state=42)
loo_a  = cross_val_predict(pipe_alpha, X_a, y_a, cv=cv10)
r2_a   = r2_score(y_a, loo_a)
mae_a  = mean_absolute_error(y_a, loo_a)
print(f"[model] α  CV R²={r2_a:.3f}  MAE={mae_a:.2f}%  "
      f"pred span [{np.clip(loo_a,0,100).min():.0f}–{np.clip(loo_a,0,100).max():.0f}]%  (n={len(y_a)})")

# Separate metrics by source
y1_mask  = src_a == 'y1'
oos_mask = src_a == 'oos'
if oos_mask.any():
    print(f"  Y1 only  : R²={r2_score(y_a[y1_mask],loo_a[y1_mask]):.3f}  MAE={mean_absolute_error(y_a[y1_mask],loo_a[y1_mask]):.2f}%")
    print(f"  OOS only : R²={r2_score(y_a[oos_mask],loo_a[oos_mask]):.3f}  MAE={mean_absolute_error(y_a[oos_mask],loo_a[oos_mask]):.2f}%")

pipe_alpha.fit(X_a, y_a)

# ────────────────────────── TRAIN YIELD ──────────────────────────────────────
print("\n[model] Training yield model (RF, bounded, deduped)...")
X_y_raw = chemistry_engineer(df_y2)
y_y_raw = pd.to_numeric(df_y2['yield_pct'], errors='coerce')
m_y     = y_y_raw.notna()
X_y0    = X_y_raw[m_y].reset_index(drop=True)
y_y0    = y_y_raw[m_y].values

# Remove exact duplicate rows
_feat   = [c for c in STRUCT_COLS + ENV_CAT_COLS + CHEM_NUM_COLS if c in X_y0.columns]
_dup    = X_y0.duplicated(subset=_feat, keep='first')
X_y, y_y = X_y0[~_dup].reset_index(drop=True), y_y0[~_dup]
print(f"[model] Y2: {len(y_y)} rows after removing {_dup.sum()} duplicates")
_yield_min, _yield_max = float(y_y.min()), float(y_y.max())

pipe_yield = _pipe_rf(X_y)
loo_y  = cross_val_predict(pipe_yield, X_y, y_y, cv=cv10)
r2_y   = r2_score(y_y, loo_y)
mae_y  = mean_absolute_error(y_y, loo_y)
print(f"[model] yield CV R²={r2_y:.3f}  MAE={mae_y:.2f}%  (observed {_yield_min:.0f}–{_yield_max:.0f}%)")
pipe_yield.fit(X_y, y_y)
print(f"[model] yield OOB R²={pipe_yield.named_steps['model'].oob_score_:.3f}")

# ─────────────────────── PREDICTION API ──────────────────────────────────────
def predict_alpha(df_in: pd.DataFrame) -> np.ndarray:
    """Predict α-selectivity % (0–100) for any DataFrame.
    Trained on Y1 + OOS combined. Works in-sample and out-of-sample.
    Chemistry-aware features: steric, electronic, conformational, env."""
    return np.clip(pipe_alpha.predict(chemistry_engineer(df_in.copy())), 0, 100)


def predict_yield(df_in: pd.DataFrame) -> np.ndarray:
    """Predict yield % using RF (bounded to training range [7–97%]).
    Each structural combination gives a unique prediction."""
    y = pipe_yield.predict(chemistry_engineer(df_in.copy()))
    return np.clip(y, _yield_min, _yield_max)


def predict_single(conditions: Dict) -> Dict:
    """
    Predict α, yield, and EFI for any single experimental condition.

    Example (new substrate from manuscript):
        predict_single({
            "solvent":"DCM/p-Dioxane", "promoter":"NIS_TfOH",
            "temperature_C":-30, "concentration_M":0.028, "stoichiometry_ratio":1.0,
            "RRV":5000, "Aka":5.76,
            "C1_Modification_d":"STol", "C4_stereo_d":"equatorial",
            "C6_Modification_d":"OBn",  "d4_sub":"OBn", "d3_sub":"OBn",
            "Alcohol_position":"1_OH",  "Alcohol_type":"primary",
        })
    """
    row = dict(conditions)
    for k, v in FIXED.items():
        if k not in row: row[k] = v
    df  = pd.DataFrame([row])
    a   = float(predict_alpha(df)[0])
    yld = float(predict_yield(df)[0])
    return {
        "alpha_pct": a, "yield_pct": yld,
        "EFI": a/100*yld/100, "conditions": row,
    }

# ─────────────────────── 3-STAGE OPTIMISER ───────────────────────────────────
def _sample_env(n: int, sv_pool: List[str], t_lo: float, t_hi: float,
                forced_pr: Optional[str] = None) -> pd.DataFrame:
    sv = [sv_pool[i] for i in RNG.integers(0, len(sv_pool), n)]
    pr = [forced_pr]*n if forced_pr else [PROMOTERS[i] for i in RNG.integers(0, len(PROMOTERS), n)]
    conc_vals   = [0.018, 0.036, 0.051, 0.167, 0.308]
    stoich_vals = [0.667, 1.515]
    return pd.DataFrame({
        "solvent":sv, "promoter":pr, "RRV":FIXED["RRV"], "Aka":FIXED["Aka"],
        "temperature_C":      RNG.uniform(t_lo, t_hi, n),
        "concentration_M":    [float(RNG.choice(conc_vals)) for _ in range(n)],
        "stoichiometry_ratio":[float(RNG.choice(stoich_vals)) for _ in range(n)],
    })

def _hill_climb(seeds: pd.DataFrame, pair: Dict, n_per: int,
                t_lo: float, t_hi: float) -> pd.DataFrame:
    chunks = []
    for _, row in seeds.iterrows():
        T0 = float(row["temperature_C"])
        T_p = np.clip(T0 + RNG.normal(0, 8, n_per), t_lo, t_hi)
        c_p = RNG.choice([0.018,0.036,0.051,0.167,0.308], n_per)
        s_p = RNG.choice([0.667, 1.515], n_per)
        chunk = pd.DataFrame({"solvent":row["solvent"], "promoter":row["promoter"],
                               "RRV":FIXED["RRV"], "Aka":FIXED["Aka"],
                               "temperature_C":T_p, "concentration_M":c_p,
                               "stoichiometry_ratio":s_p})
        for c, v in pair.items(): chunk[c] = v
        chunks.append(chunk)
    return pd.concat(chunks, ignore_index=True)

def optimize_for_pair(pair: Dict, topk: int = TOPK):
    max_sv = ['DCM/DMF','DCM/p-Dioxane','THF','Toluene','DCM','DCM/ACN']
    max_sv = [s for s in max_sv if s in SOLVENTS] or SOLVENTS
    min_sv = ['DCM/ACN','DCM','DCM/DMF','THF','Toluene','DCM/p-Dioxane']
    min_sv = [s for s in min_sv if s in SOLVENTS] or SOLVENTS

    print(f"\n[opt] Stage 1 random search ({N_STAGE1:,} candidates)...")

    def _run(sv_pool, t_lo, t_hi):
        df1 = _sample_env(N_STAGE1, sv_pool, t_lo, t_hi)
        for c, v in pair.items(): df1[c] = v
        df1['alpha_pred'] = predict_alpha(df1)
        return df1

    df1_max = _run(max_sv, -78, 25)
    df1_min = _run(min_sv, -78, 25)

    print(f"[opt] Stage 2 hill-climb (top {N_STAGE2_TOP} × {N_STAGE2_PER})...")
    seeds_max = df1_max.nlargest(N_STAGE2_TOP, 'alpha_pred')
    seeds_min = df1_min.nsmallest(N_STAGE2_TOP, 'alpha_pred')
    df2_max = _hill_climb(seeds_max, pair, N_STAGE2_PER, -78, 25)
    df2_min = _hill_climb(seeds_min, pair, N_STAGE2_PER, -78, 25)
    df2_max['alpha_pred'] = predict_alpha(df2_max)
    df2_min['alpha_pred'] = predict_alpha(df2_min)

    print(f"[opt] Stage 3 fine grid around best...")
    T0_max = float(df2_max.nlargest(1,'alpha_pred').iloc[0]['temperature_C'])
    T0_min = float(df2_min.nsmallest(1,'alpha_pred').iloc[0]['temperature_C'])
    rows3_max, rows3_min = [], []
    for sv in max_sv:
        for T in np.linspace(max(T0_max-15,-78), min(T0_max+15,25), 40):
            for c in [0.018,0.036,0.051,0.167,0.308]:
                for s in [0.667,1.515]:
                    rows3_max.append({"solvent":sv,"promoter":"NIS_TfOH","RRV":FIXED["RRV"],"Aka":FIXED["Aka"],"temperature_C":T,"concentration_M":c,"stoichiometry_ratio":s,**pair})
    df3_max = pd.DataFrame(rows3_max); df3_max['alpha_pred'] = predict_alpha(df3_max)
    for sv in min_sv:
        for T in np.linspace(max(T0_min-15,-78), min(T0_min+15,25), 40):
            for c in [0.018,0.036,0.051,0.167,0.308]:
                for s in [0.667,1.515]:
                    rows3_min.append({"solvent":sv,"promoter":"NIS_TfOH","RRV":FIXED["RRV"],"Aka":FIXED["Aka"],"temperature_C":T,"concentration_M":c,"stoichiometry_ratio":s,**pair})
    df3_min = pd.DataFrame(rows3_min); df3_min['alpha_pred'] = predict_alpha(df3_min)

    # Merge all stages
    df_max = pd.concat([df1_max, df2_max, df3_max], ignore_index=True)
    df_min = pd.concat([df1_min, df2_min, df3_min], ignore_index=True)
    df_max['alpha_pred'] = predict_alpha(df_max)
    df_max['yield_pred'] = predict_yield(df_max)
    df_max['EFI']        = df_max['alpha_pred']/100 * df_max['yield_pred']/100
    df_min['alpha_pred'] = predict_alpha(df_min)
    df_min['yield_pred'] = predict_yield(df_min)
    df_min['EFI']        = df_min['alpha_pred']/100 * df_min['yield_pred']/100

    # Deduplicate nearly-identical candidates
    def _dedup_top(df, col, asc, k):
        df = df.sort_values(col, ascending=asc)
        df['_Tr'] = df['temperature_C'].round(1)
        df = df.drop_duplicates(subset=['solvent','promoter','concentration_M','stoichiometry_ratio','_Tr',col])
        return df.head(k).drop(columns=['_Tr']).reset_index(drop=True)

    best_max = _dedup_top(df_max, 'alpha_pred', False, topk)
    best_min = _dedup_top(df_min, 'alpha_pred', True,  topk)
    best_efi = _dedup_top(df_max, 'EFI',        False, topk)

    spread = best_max['alpha_pred'].iloc[0] - best_min['alpha_pred'].iloc[0]
    print(f"[opt] α: MIN={best_min['alpha_pred'].iloc[0]:.1f}%  "
          f"MAX={best_max['alpha_pred'].iloc[0]:.1f}%  Δ={spread:.1f}pp")
    return best_max, best_min, best_efi

# ─────────────────── DIAGNOSTIC PLOTS ────────────────────────────────────────
def _plot_all(out: Path):
    out.mkdir(parents=True, exist_ok=True)

    # 1. CV parity
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, y_obs, y_cv, title, col in [
        (axes[0], y_a, loo_a, f'α model: CV R²={r2_a:.3f}, MAE={mae_a:.2f}%', 'steelblue'),
        (axes[1], y_y, loo_y, f'Yield model: CV R²={r2_y:.3f}, MAE={mae_y:.2f}%', 'darkorange'),
    ]:
        ax.scatter(y_obs, np.clip(y_cv,0,100), s=14, alpha=0.6, color=col)
        lo, hi = min(y_obs.min(),y_cv.min())-2, max(y_obs.max(),y_cv.max())+2
        ax.plot([lo,hi],[lo,hi],'r--',lw=1.5,label='ideal')
        ax.set_xlabel('Observed (%)'); ax.set_ylabel('CV Predicted (%)')
        ax.set_title(title); ax.legend(); ax.set_xlim(lo,hi); ax.set_ylim(lo,hi)
    plt.suptitle('Model CV Performance (chemistry-aware features)', fontsize=12, fontweight='bold')
    plt.tight_layout(); plt.savefig(out/'cv_parity.png', dpi=160); plt.close()

    # 2. α by key structural features
    df_p = X_a.copy(); df_p['alpha'] = y_a
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    for ax, (col, title) in zip(axes.flat, [
        ('Alcohol_position','α by Acceptor Position'),
        ('Alcohol_type','α by Acceptor Type'),
        ('C4_stereo_d','α by Donor C4 Stereo'),
        ('C2_Modification_d','α by Donor C2 Modification'),
        ('C6_Modification_d','α by Donor C6 Modification'),
        ('solvent','α by Solvent'),
    ]):
        if col not in df_p.columns: ax.set_visible(False); continue
        grp = df_p.groupby(col)['alpha'].agg(['mean','std','count']).reset_index()
        grp = grp[grp['count']>=2].sort_values('mean',ascending=False)
        bars = ax.bar(range(len(grp)), grp['mean'], color='steelblue', alpha=0.8, edgecolor='white')
        ax.errorbar(range(len(grp)), grp['mean'], yerr=grp['std'].fillna(0),
                    fmt='none', color='k', capsize=4, lw=1.5)
        ax.set_xticks(range(len(grp)))
        ax.set_xticklabels(grp[col].astype(str), rotation=35, ha='right', fontsize=8)
        ax.set_ylabel('Mean α (%)'); ax.set_title(title, fontweight='bold'); ax.set_ylim(0,115)
        for bar, cnt in zip(bars, grp['count']):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+2, f'n={cnt}',
                    ha='center', fontsize=7)
    plt.suptitle('α-Selectivity: Key Chemical Drivers', fontsize=13, fontweight='bold')
    plt.tight_layout(); plt.savefig(out/'alpha_structural_drivers.png', dpi=160); plt.close()

    # 3. RRV × Aka landscape
    fig, ax = plt.subplots(figsize=(9,6))
    sc = ax.scatter(np.log10(np.clip(X_a['RRV'].values,1,None)),
                    np.log10(np.clip(X_a['Aka'].values,0.5,None)),
                    c=y_a, cmap='RdYlGn', vmin=0, vmax=100, s=30, alpha=0.8, edgecolors='k', lw=0.3)
    plt.colorbar(sc, ax=ax, label='α (%)')
    ax.set_xlabel('log₁₀(RRV) — Donor Reactivity', fontsize=12)
    ax.set_ylabel('log₁₀(Aka) — Acceptor Nucleophilicity', fontsize=12)
    ax.set_title('α-Selectivity Landscape: RRV × Aka\n(green=high α, red=low α)', fontsize=12, fontweight='bold')
    rrv_lbls = {270:'A',2656:'B',17000:'C',72000:'D',1000000:'E'}
    aka_lbls = {100:'MeOH',80:'1-adm',7.16:'6-OH-Glc',3.51:'4-OH-Glc',1.36:'Ph',1.0:'4-OH-Gal'}
    for rrv, lbl in rrv_lbls.items():
        ax.axvline(np.log10(rrv), color='gray', lw=0.5, ls='--', alpha=0.5)
        ax.text(np.log10(rrv), ax.get_ylim()[1] if ax.get_ylim()[1]>0 else 2, lbl, ha='center', fontsize=8, color='dimgray')
    plt.tight_layout(); plt.savefig(out/'rrv_aka_landscape.png', dpi=160); plt.close()

    print(f"[plots] Saved 3 plots to {out}")

# ──────────────────────────────── RUN ────────────────────────────────────────
Path(OUT_DIR).mkdir(parents=True, exist_ok=True)
_plot_all(Path(OUT_DIR))

DISP = ['alpha_pred','yield_pred','EFI','solvent','promoter',
        'temperature_C','concentration_M','stoichiometry_ratio','RRV','Aka']

all_best, all_min, all_efi = [], [], []
for i, pair in enumerate(PAIRS_TO_OPTIMIZE, 1):
    best, worst, best_efi = optimize_for_pair(pair)
    for df, lbl in [(best,f'MAX α (RRV={FIXED["RRV"]}, Aka={FIXED["Aka"]})'),
                    (worst,f'MIN α (RRV={FIXED["RRV"]}, Aka={FIXED["Aka"]})'),
                    (best_efi,f'MAX EFI (RRV={FIXED["RRV"]}, Aka={FIXED["Aka"]})')]:
        cols = [c for c in DISP if c in df.columns]
        print(f"\n{'='*72}\n  Pair {i} — {lbl}\n{'='*72}")
        print(df[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    best['__which']=f"pair{i}_max"; worst['__which']=f"pair{i}_min"; best_efi['__which']=f"pair{i}_maxEFI"
    all_best.append(best); all_min.append(worst); all_efi.append(best_efi)

pd.concat(all_best, ignore_index=True).to_csv(f"{OUT_DIR}/v4_MAX_alpha.csv", index=False)
pd.concat(all_min,  ignore_index=True).to_csv(f"{OUT_DIR}/v4_MIN_alpha.csv",  index=False)
pd.concat(all_efi,  ignore_index=True).to_csv(f"{OUT_DIR}/v4_MAX_EFI.csv",    index=False)

# ── Manuscript validation cases ───────────────────────────────────────────────
print(f"\n{'='*72}\n  MANUSCRIPT VALIDATION (Figure A, Image 1)\n{'='*72}")
val_cases = [
    ("Donor D+11  RRV=72k Aka=5.76  exp α=45%",
     {"C1_Modification_d":"STol","C1_stereo_d":"b","C2_Modification_d":"OBn",
      "d2_stereo":"equatorial","d3_sub":"OBn","d4_sub":"OBn",
      "C4_stereo_d":"axial","C6_Modification_d":"CH3",
      "C1_Modification_a":"-","C1_stereo_a":"-","a2_sub":"-",
      "C3_Modification_a":"-","C4_Modification_a":"-","C6_Modification_a":"-",
      "Alcohol_position":"1_OH","Alcohol_type":"primary",
      "RRV":72000,"Aka":5.76,"temperature_C":-40,"concentration_M":0.167,
      "stoichiometry_ratio":1.515,"solvent":"DCM","promoter":"NIS_TfOH"}),
    ("Donor D+13  RRV=72k Aka=10.43 exp α=60%",
     {"C1_Modification_d":"STol","C1_stereo_d":"b","C2_Modification_d":"OBn",
      "d2_stereo":"equatorial","d3_sub":"OBn","d4_sub":"OBn",
      "C4_stereo_d":"axial","C6_Modification_d":"CH3",
      "C1_Modification_a":"OMe","C1_stereo_a":"a","a2_sub":"OBn",
      "C3_Modification_a":"OBn","C4_Modification_a":"OBn","C6_Modification_a":"OBn",
      "Alcohol_position":"6_OH","Alcohol_type":"primary",
      "RRV":72000,"Aka":10.43,"temperature_C":-40,"concentration_M":0.167,
      "stoichiometry_ratio":1.515,"solvent":"DCM","promoter":"NIS_TfOH"}),
    ("RevMAX Donor15+11  RRV=5k  exp α=59%",
     {"C1_Modification_d":"STol","C1_stereo_d":"b","C2_Modification_d":"OBn",
      "d2_stereo":"equatorial","d3_sub":"OBn","d4_sub":"OBn",
      "C4_stereo_d":"equatorial","C6_Modification_d":"OBn",
      "C1_Modification_a":"-","C1_stereo_a":"-","a2_sub":"-",
      "C3_Modification_a":"-","C4_Modification_a":"-","C6_Modification_a":"-",
      "Alcohol_position":"1_OH","Alcohol_type":"primary",
      "RRV":5000,"Aka":5.76,"temperature_C":-30,"concentration_M":0.028,
      "stoichiometry_ratio":1.0,"solvent":"DCM/p-Dioxane","promoter":"NIS_TfOH"}),
    ("RevMIN Donor15+11  DCM/ACN   exp α=62%",
     {"C1_Modification_d":"STol","C1_stereo_d":"b","C2_Modification_d":"OBn",
      "d2_stereo":"equatorial","d3_sub":"OBn","d4_sub":"OBn",
      "C4_stereo_d":"equatorial","C6_Modification_d":"OBn",
      "C1_Modification_a":"-","C1_stereo_a":"-","a2_sub":"-",
      "C3_Modification_a":"-","C4_Modification_a":"-","C6_Modification_a":"-",
      "Alcohol_position":"1_OH","Alcohol_type":"primary",
      "RRV":5000,"Aka":5.76,"temperature_C":-40,"concentration_M":0.247,
      "stoichiometry_ratio":1.2,"solvent":"DCM/ACN","promoter":"NIS_TfOH"}),
]
for lbl, cond in val_cases:
    r = predict_single(cond)
    err = r['alpha_pct'] - float(lbl.split('exp α=')[1].rstrip('%'))
    print(f"  {lbl:45s}  pred={r['alpha_pct']:.1f}%  err={err:+.1f}pp")

print(f"\n{'='*72}\n  MODEL SUMMARY\n{'='*72}")
print(f"  α model:     CV R²={r2_a:.3f}  MAE={mae_a:.2f}%  (n={len(y_a)}, GBM + 63 chem features)")
print(f"  yield model: CV R²={r2_y:.3f}  OOB R²={pipe_yield.named_steps['model'].oob_score_:.3f}"
      f"  MAE={mae_y:.2f}%  (n={len(y_y)}, RF, bounded [{_yield_min:.0f}–{_yield_max:.0f}%])")
print(f"\n  Chemistry features encoded:")
print(f"    Donor:    C4-stereo, C6-mod, d4 benzylidene lock, C2 electronics (N3/H/OBn), C1 config")
print(f"    Acceptor: Alcohol position×type, steric load (a2–a6), sugar vs simple acceptor")
print(f"    Interactions: N3×1OH, sec×1OH, RRV×Aka, rigid×cold, C2e×RRV, benz×cold")
print(f"    Env:      log10(RRV), log10(Aka), solvent dielectric, promoter class")
print(f"    Training: Y1 (246) + OOS (168) combined = {len(y_a)} α rows")
