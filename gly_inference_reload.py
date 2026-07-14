# ==============================================================================
# GLY INFERENCE — Reload saved model and predict (no training required)
# Load gly-unified-bidirectional-FINAL.pkl and run forward/reverse predictions
# ==============================================================================
import os, re, joblib, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

MODEL_PATH = "/Users/sabborfizza/Desktop/DESKTOP!/Desktop/GLY-Predictions/gly-unified-bidirectional-FINAL.pkl"
EPS = 1e-9

# ── Chemical lookup tables (must be present for chemistry_engineer) ──────────
_STERIC={'H':0.,'F':0.5,'CH3':0.6,'OMe':1.,'OH':0.9,'N3':1.1,'OBn':2.4,'OBz':2.,'OAc':1.6,'NHCbz':2.9,'4_6_OCHPh':3.2,'1_2_acetonide':1.8,'3_4_acetonide':1.8,'STol':2.7,'-':0.,'nan':0.,'':0.}
_C2_ELECTRONIC={'H':0.6,'N3':-1.,'OBn':0.1,'OBz':-0.4,'OMe':0.2,'OH':0.2,'-':0.,'nan':0.,'':0.}
_PARTICIPATION={'OBz':1.,'OAc':1.,'OBn':0.,'H':0.,'CH3':0.,'N3':0.,'-':0.,'nan':0.,'':0.,'4_6_OCHPh':0.,'STol':0.}
_DIELECTRIC={'DCM':8.9,'ACN':37.5,'THF':7.6,'Toluene':2.4,'DMF':36.7,'p-Dioxane':2.2,'DCM/ACN':23.,'DCM/DMF':22.,'DCM/p-Dioxane':5.6}

def chemistry_engineer(df):
    """Identical to training-time feature engineering — do not modify."""
    df=df.copy(); n=len(df)
    def sv(col,default): return df[col].astype(str) if col in df.columns else pd.Series([default]*n,index=df.index)
    for c in ['RRV','Aka','temperature_C','concentration_M','stoichiometry_ratio']:
        df[c]=pd.to_numeric(df.get(c,np.nan),errors='coerce')
    RRV=df['RRV'].fillna(2656).values; Aka=df['Aka'].fillna(3.51).values
    T=df['temperature_C'].fillna(-40.).values; C=df['concentration_M'].fillna(0.167).values; S=df['stoichiometry_ratio'].fillna(1.515).values
    df['log_RRV']=np.log10(np.clip(RRV,1,None)); df['log_Aka']=np.log10(np.clip(Aka,0.5,None))
    df['log_RRV2']=df['log_RRV']**2; df['log_Aka2']=df['log_Aka']**2; df['RRV_x_Aka']=df['log_RRV']*df['log_Aka']
    df['temp_cold']=np.clip(-T,0,80); df['temp2']=T**2; df['log_conc']=np.log10(np.clip(C,1e-4,None)); df['stoich']=S
    c4=sv('C4_stereo_d','equatorial').str.lower(); df['C4_axial']=(c4=='axial').astype(float)
    c6=sv('C6_Modification_d','OBn'); df['C6_CH3']=(c6=='CH3').astype(float)
    d4s=sv('d4_sub','OBn'); df['d4_benzylidene']=d4s.str.contains('4_6_OCHPh',na=False).astype(float)
    df['donor_rigidity']=df.apply(lambda r: min((1. if '4_6_OCHPh' in str(r.get('d4_sub','')) else 0.)+(0.5 if str(r.get('C6_Modification_d',''))=='CH3' else 0.1 if str(r.get('C6_Modification_d',''))=='OBn' else 0.),1.5),axis=1)
    c2=sv('C2_Modification_d','OBn'); df['C2_N3']=(c2=='N3').astype(float); df['C2_H']=(c2=='H').astype(float)
    df['C2_electronic']=c2.map(_C2_ELECTRONIC).fillna(0.); df['C2_steric']=c2.map(_STERIC).fillna(1.5)
    d3s=sv('d3_sub','OBn'); df['d3_participation']=d3s.map(_PARTICIPATION).fillna(0.)
    c1s=sv('C1_stereo_d','b').str.lower(); df['C1_alpha_donor']=(c1s=='a').astype(float)
    c1m=sv('C1_Modification_d','STol'); df['LG_STol']=(c1m=='STol').astype(float); df['LG_imidate']=c1m.str.contains('imidate',case=False,na=False).astype(float)
    df['acceptor_axial_demand']=df.apply(lambda r: (1.5 if 'secondary' in str(r.get('Alcohol_type','')).lower() and r.get('Alcohol_position','')=='1_OH' else (-0.5 if str(r.get('Alcohol_type','')).lower()=='primary' and r.get('Alcohol_position','')=='1_OH' else 0.8 if 'secondary' in str(r.get('Alcohol_type','')).lower() and r.get('Alcohol_position','')=='4_OH' else -0.3 if r.get('Alcohol_position','')=='6_OH' else 0.)),axis=1)
    ap=sv('Alcohol_position','1_OH'); at=sv('Alcohol_type','primary').str.lower()
    df['alc_1OH']=(ap=='1_OH').astype(float); df['alc_4OH']=(ap=='4_OH').astype(float); df['alc_6OH']=(ap=='6_OH').astype(float)
    df['alc_secondary']=at.isin(['secondary']).astype(float); df['alc_primary']=(at=='primary').astype(float); df['alc_tertiary']=(at=='tertiary').astype(float)
    for ca,fn in [('C1_Modification_a','a_C1_st'),('a2_sub','a_C2_st'),('C4_Modification_a','a_C4_st'),('C6_Modification_a','a_C6_st')]:
        df[fn]=df[ca].astype(str).map(_STERIC).fillna(1.5) if ca in df.columns else pd.Series([0.]*n,index=df.index)
    df['acceptor_total_st']=df['a_C1_st']+df['a_C2_st']+df['a_C4_st']+df['a_C6_st']
    c1a=sv('C1_Modification_a','-'); df['acceptor_is_sugar']=(~c1a.isin(['-','nan',''])).astype(float)
    df['N3_x_1OH']=df['C2_N3']*df['alc_1OH']; df['N3_x_Aka']=df['C2_N3']*df['log_Aka']
    df['rigid_x_cold']=df['donor_rigidity']*df['temp_cold']; df['axial_CH3']=df['C4_axial']*df['C6_CH3']
    df['sec_1OH']=df['alc_secondary']*df['alc_1OH']; df['primary_x_Aka']=df['alc_primary']*df['log_Aka']
    df['C2e_x_RRV']=df['C2_electronic']*df['log_RRV']; df['benz_x_cold']=df['d4_benzylidene']*df['temp_cold']
    solv=sv('solvent','DCM'); df['solvent_diel']=solv.str.split('/').str[-1].map(_DIELECTRIC).fillna(8.9)
    df['solvent_ACN']=solv.str.contains('ACN',na=False).astype(float); df['solvent_polar']=np.log10(df['solvent_diel'].clip(lower=1.))
    df['cold_x_polar']=df['temp_cold']*df['solvent_polar']
    pr=sv('promoter','NIS_TfOH')
    df['promoter_NIS']=pr.str.contains('NIS',na=False).astype(float); df['promoter_TMSOTf']=pr.str.contains('TMSOTf',na=False).astype(float); df['promoter_TolSCl']=pr.str.contains('TolSCl',na=False).astype(float)
    return df

# ── Load bundle ────────────────────────────────────────────────────────────────
print(f"[load] Loading model from {MODEL_PATH} …")
_b = joblib.load(MODEL_PATH)

# ── Prediction functions ───────────────────────────────────────────────────────
def predict_alpha(df: pd.DataFrame) -> np.ndarray:
    """Predict α-selectivity (0–100%)."""
    e = chemistry_engineer(df)
    return np.clip(_b['w_gbm'] * _b['pipe_gbm_alpha'].predict(e) +
                   _b['w_rf']  * _b['pipe_rf_alpha'].predict(e),  0., 100.)

def predict_yield(df: pd.DataFrame) -> np.ndarray:
    """Predict yield (%) — bounded to training range."""
    e = chemistry_engineer(df)
    return np.clip(_b['pipe_rf_yield'].predict(e), _b['yield_min'], _b['yield_max'])

def efi_general(df: pd.DataFrame, a_pred: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Compute EFI index (mechanistic metric, k~0.015)."""
    RRV = pd.to_numeric(df.get('RRV', _b['fixed'].get('RRV',5000)), errors='coerce').fillna(5000).values
    Aka = pd.to_numeric(df.get('Aka', _b['fixed'].get('Aka', 12)),  errors='coerce').fillna(12).values
    T   = pd.to_numeric(df.get('temperature_C', -40), errors='coerce').fillna(-40).values
    C   = pd.to_numeric(df.get('concentration_M', 0.167), errors='coerce').fillna(0.167).values
    S   = pd.to_numeric(df.get('stoichiometry_ratio', 1.5), errors='coerce').fillna(1.5).values
    Xf  = np.column_stack([np.log1p(RRV), np.log1p(Aka), T, T**2, np.log1p(C), S])
    n_use = min(len(_b['ridge_efi'].coef_), Xf.shape[1])
    hsum  = _b['ridge_efi'].intercept_ + np.dot(Xf[:, :n_use], _b['ridge_efi'].coef_[:n_use])
    return _b['k_cal'] * ((a_pred/100.) * (y_pred/100.) + EPS) / np.exp(hsum)

def predict_single(conditions: dict) -> dict:
    """Single-row forward prediction. Missing keys filled with model defaults."""
    row = {**conditions}
    for k, v in _b['fixed'].items():
        if k not in row: row[k] = v
    df = pd.DataFrame([row])
    a  = float(predict_alpha(df)[0])
    y  = float(predict_yield(df)[0])
    e  = float(efi_general(df, np.array([a]), np.array([y]))[0])
    return {'alpha_pct': a, 'yield_pct': y, 'EFI': e,
            'alpha_beta_ratio': f"{a:.0f}/{100-a:.0f}"}

print(f"[load] Model v{_b['meta'].get('version')}  "
      f"α R²={_b['meta'].get('r2_hybrid_alpha'):.4f}  MAE={_b['meta'].get('mae_hybrid_alpha'):.2f}%")
print("[load] Ready. Use predict_single(dict), predict_alpha(df), predict_yield(df), efi_general(df,a,y)")

# ── Example predictions ────────────────────────────────────────────────────────
if __name__ == "__main__":
    result = predict_single({
        "C1_Modification_d":"STol","C1_stereo_d":"equatorial","C2_Modification_d":"OBn",
        "d2_stereo":"equatorial","d3_sub":"OBn","d4_sub":"OBn",
        "C4_stereo_d":"equatorial","C6_Modification_d":"OBz",
        "C1_Modification_a":"-","C1_stereo_a":"-","a2_sub":"-",
        "C3_Modification_a":"-","C4_Modification_a":"-","C6_Modification_a":"-",
        "Alcohol_position":"1_OH","Alcohol_type":"primary",
        "solvent":"DCM/DMF","promoter":"NIS_TfOH",
        "temperature_C":-30,"concentration_M":0.028,"stoichiometry_ratio":1.0,
        "RRV":5838,"Aka":100,
    })
    print(f"\nExample prediction:")
    print(f"  α = {result['alpha_pct']:.1f}%  yield = {result['yield_pct']:.1f}%  "
          f"EFI = {result['EFI']:.4f}  α/β = {result['alpha_beta_ratio']}")
