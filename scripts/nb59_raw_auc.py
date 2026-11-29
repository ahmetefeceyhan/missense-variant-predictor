"""NB59 ek kontrol: kalibrasyon-bagimsiz (ham skor) test AUC + DeLong.

Neden: NB59 kollari kalibrasyonu OOF ECE-min ile secer (A0/A1/A3 isotonic, A2 platt).
Isotonic, train tahminlerine (train F1 ~ 1.0) fit edildiginde genis duz basamaklar ve
cok sayida esit skor uretir; bu da test AUC'sini dusurur. Platt monoton ve kesin artandir,
AUC'yi degistirmez. Sonuc: kalibre skor uzerindeki AUC/DeLong, kol farkini degil
kalibrasyon farkini olcer. Bu script her kolun final modelini kayitli checkpoint'lerden
(top-200 + Optuna best params) yeniden fit eder, ham skor AUC'sini hesaplar ve kalibre
skoru yeniden ureterek kayitli test_proba.npy ile birebir eslestigini dogrular.

Kullanim:
  python scripts/nb59_raw_auc.py --work-dir results/v42_63k_feature_family_ablation/work
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nb59_family_ablation as W  # noqa: E402

ARMS = ['A0_full', 'A1_no_freq', 'A2_no_meta', 'A3_no_meta_no_freq']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--project-root', default=os.path.dirname(HERE))
    ap.add_argument('--data', default=None)
    ap.add_argument('--work-dir', required=True)
    ap.add_argument('--cores', type=int, default=2)  # Colab kosusu cores=2 ile yapildi
    a = ap.parse_args()

    import lightgbm as lgb
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import OrdinalEncoder

    data = a.data or os.path.join(a.project_root, 'data', '63k_genis', 'missense_63k.parquet')
    ctx = W.setup(a.project_root, data)
    df_train, df_test = ctx['df_train'], ctx['df_test']
    y_train, y_test, sw, spw = ctx['y_train'], ctx['y_test'], ctx['sw'], ctx['spw']
    yt = y_test.values

    raw, cal, out = {}, {}, {}
    for arm in ARMS:
        res = json.load(open(os.path.join(a.work_dir, f'{arm}__result.json')))
        cols = json.load(open(os.path.join(a.work_dir, f'{arm}__ranking.json')))['feature_cols']
        cats = [c for c in ctx['cat_all'] if c in cols]
        X_tr, X_te = df_train[cols].copy(), df_test[cols].copy()
        if cats:
            enc = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
            X_tr[cats] = enc.fit_transform(X_tr[cats].astype(str).fillna('__NA__'))
            X_te[cats] = enc.transform(X_te[cats].astype(str).fillna('__NA__'))
        p = dict(n_estimators=300, learning_rate=0.05, random_state=ctx['SEED'], verbosity=-1,
                 scale_pos_weight=spw, n_jobs=a.cores)
        p.update(res['best_params'])
        m = lgb.LGBMClassifier(**p).fit(X_tr, y_train, sample_weight=sw)
        p_tr, p_te = m.predict_proba(X_tr)[:, 1], m.predict_proba(X_te)[:, 1]
        if res['calibration'] == 'isotonic':
            c = IsotonicRegression(out_of_bounds='clip').fit(p_tr, y_train.values)
            p_cal = c.predict(p_te)
        elif res['calibration'] == 'platt':
            c = LogisticRegression().fit(p_tr.reshape(-1, 1), y_train.values)
            p_cal = c.predict_proba(p_te.reshape(-1, 1))[:, 1]
        else:
            p_cal = p_te
        saved = np.load(os.path.join(a.work_dir, f'{arm}__test_proba.npy'))
        max_dev = float(np.max(np.abs(saved - p_cal)))
        raw[arm], cal[arm] = p_te, saved
        out[arm] = {
            'calibration': res['calibration'],
            'reproduced_max_abs_dev': max_dev,
            'test_auc_raw': float(roc_auc_score(yt, p_te)),
            'test_auc_calibrated': float(roc_auc_score(yt, saved)),
            'n_unique_calibrated_test': int(len(np.unique(saved))),
            'n_unique_raw_test': int(len(np.unique(p_te))),
        }
        np.save(os.path.join(a.work_dir, f'{arm}__test_proba_raw.npy'), p_te)
        print(arm, json.dumps(out[arm]), flush=True)

    for arm in ARMS[1:]:
        a1, a2, d, pv = W.delong(yt, raw[arm], raw['A0_full'])
        out[arm].update({'delta_auc_raw_vs_A0': float(d), 'delong_p_raw': float(pv)})
        print(arm, f'raw AUC {a1:.4f} vs A0 {a2:.4f}  diff={d:+.4f}  DeLong p={pv:.3g}', flush=True)

    json.dump(out, open(os.path.join(a.work_dir, 'nb59_raw_auc.json'), 'w'), indent=1)
    print('NB59_RAW_AUC_JSON', json.dumps(out))


if __name__ == '__main__':
    main()
