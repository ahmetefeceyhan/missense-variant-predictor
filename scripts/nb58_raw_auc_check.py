"""NB58 ek kontrol: frozen model (NB54) ham skoru ile DITTO arasinda DeLong.

NB58, kalibre (isotonic) skor uzerinde AUC 0.9976 vs 0.9974 (DeLong p=0.552) buldu.
Isotonic, train tahminine fit edildigi icin test skorlarini 280 farkli degere indirir;
esit skorlar AUC'yi dusurur. Bu script ayni modeli ham skorla tekrar karsilastirir.
Kullanim: python scripts/nb58_raw_auc_check.py
"""
import json, os, sys
import joblib, numpy as np, pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import nb59_family_ablation as W  # noqa: E402

ctx = W.setup(ROOT, os.path.join(ROOT, 'data', '63k_genis', 'missense_63k.parquet'))
M = os.path.join(ROOT, 'models', 'v31_63k')
man = json.load(open(os.path.join(M, 'nb54_model_manifest.json')))
model = joblib.load(os.path.join(M, 'nb54_final_lgbm_model.joblib'))
enc = joblib.load(os.path.join(M, 'nb54_cat_encoder.joblib'))
iso = joblib.load(os.path.join(M, 'nb54_isotonic_calibrator.joblib'))
X = ctx['df_test'][man['feature_cols']].copy()
cats = list(enc.feature_names_in_)
X[cats] = enc.transform(X[cats].astype(str).fillna('__NA__'))
raw = model.predict_proba(X)[:, 1]
cal = iso.predict(raw)
pp = pd.read_csv(os.path.join(ROOT, 'results', 'v41_63k_ditto_paired', 'nb58_paired_predictions.csv'))
assert (pp.y_true.values == ctx['y_test'].values).all()
assert np.max(np.abs(cal - pp.model_proba.values)) < 1e-12  # NB58 kalibre skoru birebir
y, d = pp.y_true.values, pp.ditto_score.values
out = {'n': int(len(y)), 'n_unique_model_calibrated': int(len(np.unique(cal))),
       'n_unique_model_raw': int(len(np.unique(raw))), 'n_unique_ditto': int(len(np.unique(d)))}
for name, s in (('calibrated', cal), ('raw', raw)):
    a1, a2, diff, p = W.delong(y, s, d)
    out[name] = {'auc_model': float(a1), 'auc_ditto': float(a2), 'auc_diff': float(diff), 'delong_p': float(p),
                 'auc_pr_model': float(average_precision_score(y, s))}
out['auc_pr_ditto'] = float(average_precision_score(y, d))
json.dump(out, open(os.path.join(ROOT, 'results', 'v41_63k_ditto_paired', 'nb58_raw_score_check.json'), 'w'), indent=1)
print(json.dumps(out, indent=1))
