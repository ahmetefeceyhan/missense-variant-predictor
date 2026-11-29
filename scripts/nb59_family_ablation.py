# -*- coding: utf-8 -*-
"""NB59 worker -- 63k feature-family ablation, one arm per process.

notebooks/59_63k_feature_family_ablation_colab.ipynb bu dosyayi her kol icin ayri
bir surec olarak baslatir (paralel). Tek basina da calisir:

    python scripts/nb59_family_ablation.py --arm A1_no_freq --work-dir /tmp/nb59 \
        --data data/63k_genis/missense_63k.parquet --cores 3

Her kol icin feature'a bagli recete adimlari yalnizca TRAIN bolumunde yeniden uretilir:
train-only top-200 (XGB importance) -> Optuna TPE (NB53 arama uzayi/objective) ->
OOF kalibrasyon secimi (ECE-min) + F1-max esik -> final fit -> test'te tek degerlendirme.

Hiz: 39k x 200 boyutunda LightGBM thread'lerle zayif olceklenir (olculen: 1 thread 11.1 s,
2 thread 6.9 s, 8 thread 6.0 s / fit). Bu yuzden cekirdekler tek modele degil, paralel
fold'lara dagitilir; matematik sirali calismayla aynidir (ayni fold'lar, ayni seed).
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

ARM_NAMES = ('A0_full', 'A1_no_freq', 'A2_no_meta', 'A3_no_meta_no_freq')
FREQ_PREFIXES = ('gnomad', 'allofus', 'alfa', 'hgdp', 'thousandgenomes', 'uk10k',
                 'esp6500', 'abraom', 'regeneron')
TOP_K = 200


# ---------------------------------------------------------------------------
# Veri / aile tanimlari
# ---------------------------------------------------------------------------
def setup(project_root, data_path, smoke=False):
    sys.path.insert(0, project_root)
    from config import SEED, TEST_SIZE
    from src import columns_63k as C63

    R = lambda *p: os.path.join(project_root, 'results', *p)
    df = pd.read_parquet(data_path)
    split = json.load(open(R('v35_63k_final', 'nb54_split_indices.json')))
    recipe_v2 = json.load(open(R('v34_63k_optimization', 'nb53_champion_recipe_v2.json')))
    nb52 = json.load(open(R('v33_63k_baseline', 'nb52_champion_recipe.json')))
    col_lists = json.load(open(R('v31_63k_prep', 'nb50_column_lists.json')))
    assert split['seed'] == SEED and split['test_size'] == TEST_SIZE

    # Butunluk: NB54'un kullandigi dedup-sonrasi parquet mi?
    assert len(df) == 60961, f'Beklenen 60,961 satir, gelen {len(df)} -- yanlis parquet surumu'
    ref = pd.read_csv(R('v35_63k_final', 'nb54_test_errors.csv'))
    test_idx, train_idx = split['test_idx'], split['train_idx']
    assert (df.loc[test_idx, 'Label'].astype(int).values == ref['y_true'].values).all(), 'Test etiketleri NB54 ile uyusmuyor'
    assert (df.loc[test_idx, C63.GENE_GROUP_COL].astype(str).values == ref['gene'].astype(str).values).all()

    impl = {'model_family': 'lgbm', 'missing_strategy': 'native_nan', 'class_balancing': 'scale_pos_weight',
            'feature_engineering': 'no_fe', 'feature_set': 'top200', 'sample_weight_col': 'label_conf'}
    assert all(nb52.get(k) == v for k, v in impl.items()), {k: nb52.get(k) for k in impl}

    df_train = df.loc[train_idx].reset_index(drop=True)
    df_test = df.loc[test_idx].reset_index(drop=True)
    if smoke:
        df_train = df_train.sample(6000, random_state=SEED).reset_index(drop=True)

    exclude = set(C63.NON_FEATURE_COLS) | {'Label', 'label_conf', 'Label_qualified', 'Label_excluded'}
    candidates = [c for c in df.columns if c not in exclude]
    assert len(candidates) == 484, len(candidates)
    cat_all = [c for c in C63.classify_columns(df, exclude_cols=exclude)['categorical'] if c in candidates]
    meta = set(col_lists['meta_score_cols'] + col_lists['meta_rankscore_cols'] + col_lists['meta_pred_cols'])
    freq = {c for c in candidates if c.split('__')[0].startswith(FREQ_PREFIXES)}
    assert not (meta & freq) and meta <= set(candidates)

    y_train = df_train['Label'].astype(int)
    y_test = df_test['Label'].astype(int)
    return {
        'SEED': SEED, 'C63': C63, 'df_train': df_train, 'df_test': df_test,
        'y_train': y_train, 'y_test': y_test, 'groups_train': df_train[C63.GENE_GROUP_COL],
        'sw': df_train[recipe_v2['sample_weight_col']].values,
        'spw': (y_train == 0).sum() / (y_train == 1).sum(),
        'floor_test': C63.floor_f1(y_test.mean()),
        'candidates': candidates, 'cat_all': cat_all, 'meta': meta, 'freq': freq,
        'arms': {'A0_full': set(), 'A1_no_freq': freq, 'A2_no_meta': meta, 'A3_no_meta_no_freq': meta | freq},
        'recipe_v2': recipe_v2,
    }


# ---------------------------------------------------------------------------
# Istatistik yardimcilari (NB58 ile ayni)
# ---------------------------------------------------------------------------
def ece(y, p, n_bins=10):
    bins = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for i in range(n_bins):
        m = (p >= bins[i]) & ((p < bins[i + 1]) if i < n_bins - 1 else (p <= bins[i + 1]))
        if m.sum():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return e


def _midrank(x):
    o = np.argsort(x, kind='mergesort')
    xs = x[o]
    n = len(x)
    t = np.zeros(n)
    i = 0
    while i < n:
        j = i
        while j < n and xs[j] == xs[i]:
            j += 1
        t[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    r = np.empty(n)
    r[o] = t
    return r


def delong(y, s1, s2):
    from scipy import stats
    pos = y == 1
    m, n = pos.sum(), (~pos).sum()
    aucs, v01, v10 = [], [], []
    for s in (s1, s2):
        tx, ty = _midrank(s[pos]), _midrank(s[~pos])
        tz = _midrank(np.concatenate([s[pos], s[~pos]]))
        aucs.append(tz[:m].sum() / (m * n) - (m + 1) / (2 * n))
        v01.append((tz[:m] - tx) / n)
        v10.append(1 - (tz[m:] - ty) / m)
    S = np.cov(np.vstack(v01)) / m + np.cov(np.vstack(v10)) / n
    d = aucs[0] - aucs[1]
    se = np.sqrt(S[0, 0] + S[1, 1] - 2 * S[0, 1])
    return aucs[0], aucs[1], d, (float(2 * stats.norm.sf(abs(d / se))) if se > 0 else 1.0)


def mcnemar_exact(err_a, err_b):
    from scipy import stats
    b, c = int((err_a & ~err_b).sum()), int((~err_a & err_b).sum())
    return b, c, (float(stats.binomtest(min(b, c), b + c, 0.5).pvalue) if b + c else 1.0)


# ---------------------------------------------------------------------------
# Bir kol
# ---------------------------------------------------------------------------
def run_arm(ctx, arm, work_dir, n_trials, cores, log=print):
    import lightgbm as lgb
    import optuna
    import xgboost as xgb
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import confusion_matrix, f1_score, matthews_corrcoef, roc_auc_score
    from sklearn.model_selection import GroupKFold, StratifiedKFold
    from sklearn.preprocessing import OrdinalEncoder
    from src.metrics import compute_all_metrics, optimize_threshold
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    SEED = ctx['SEED']
    df_train, df_test = ctx['df_train'], ctx['df_test']
    y_train, y_test, sw, spw = ctx['y_train'], ctx['y_test'], ctx['sw'], ctx['spw']
    fold_workers = max(1, min(5, cores))
    lgb_threads = max(1, cores // fold_workers)

    def ck_path(stage):
        return os.path.join(work_dir, f'{arm}__{stage}.json')

    def load_ck(stage):
        p = ck_path(stage)
        return json.load(open(p)) if os.path.exists(p) else None

    def save_ck(stage, obj):
        tmp = ck_path(stage) + '.tmp'
        json.dump(obj, open(tmp, 'w'), indent=1, default=float)
        os.replace(tmp, ck_path(stage))

    def lgbm(params, threads=lgb_threads):
        p = dict(n_estimators=300, learning_rate=0.05, random_state=SEED, verbosity=-1,
                 scale_pos_weight=spw, n_jobs=threads)
        p.update(params or {})
        return lgb.LGBMClassifier(**p)

    t_arm = time.time()
    pool = [c for c in ctx['candidates'] if c not in ctx['arms'][arm]]

    # 1) Train-only top-200 (NB57)
    ck = load_ck('ranking')
    if ck is None:
        cats_pool = [c for c in ctx['cat_all'] if c in pool]
        X = df_train[pool].copy()
        if cats_pool:
            enc = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
            X[cats_pool] = enc.fit_transform(X[cats_pool].astype(str).fillna('__NA__'))
        m = xgb.XGBClassifier(n_estimators=300, learning_rate=0.05, random_state=SEED,
                              eval_metric='logloss', verbosity=0, n_jobs=cores)
        m.fit(X, y_train)
        imp = pd.Series(m.feature_importances_, index=pool).sort_values(ascending=False)
        ck = {'feature_cols': imp.head(min(TOP_K, len(pool))).index.tolist(), 'n_pool': len(pool)}
        save_ck('ranking', ck)
    cols = ck['feature_cols']
    cats = [c for c in ctx['cat_all'] if c in cols]
    log(f'[{arm}] havuz={len(pool)} -> top-{len(cols)} (kategorik {len(cats)}); '
        f"meta={len(set(cols) & ctx['meta'])} frekans={len(set(cols) & ctx['freq'])}; "
        f'cores={cores} (paralel fold={fold_workers} x lgbm thread={lgb_threads})')

    # Fold dilimleri bir kez hazirlanir (native kategorik + native NaN, NB53 Optuna sozlesmesi)
    Xc = df_train[cols]
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(df_train, y_train))
    sl = [(Xc.iloc[tr], y_train.iloc[tr], sw[tr], Xc.iloc[va], y_train.iloc[va], va) for tr, va in folds]
    pool_ex = ThreadPoolExecutor(max_workers=fold_workers)  # LightGBM C cagrilari GIL'i birakir

    def _fold(args, params):
        Xtr, ytr, swtr, Xva, yva, va = args
        m = lgbm(params).fit(Xtr, ytr, sample_weight=swtr)
        return va, yva, m.predict_proba(Xva)[:, 1]

    def cv_mean_f1(params):
        outs = list(pool_ex.map(lambda a: _fold(a, params), sl))
        f1s = [f1_score(yva, (p >= 0.5).astype(int)) for _, yva, p in outs]
        return float(np.mean(f1s)), float(np.std(f1s))

    def oof(params, splits):
        out = np.zeros(len(df_train))
        args = [(Xc.iloc[tr], y_train.iloc[tr], sw[tr], Xc.iloc[va], y_train.iloc[va], va) for tr, va in splits]
        for va, _, p in pool_ex.map(lambda a: _fold(a, params), args):
            out[va] = p
        return out

    # 2) Optuna -- kola ozel SQLite (paralel kollar ayni DB'ye yazmasin)
    storage = f'sqlite:///{os.path.join(work_dir, f"{arm}__optuna.db")}'
    study = optuna.create_study(study_name=f'nb59_{arm}', storage=storage, load_if_exists=True,
                                direction='maximize', sampler=optuna.samplers.TPESampler(seed=SEED))

    def objective(trial):
        params = {
            'num_leaves': trial.suggest_int('num_leaves', 15, 255),
            'max_depth': trial.suggest_int('max_depth', 3, 12),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
            'n_estimators': trial.suggest_int('n_estimators', 100, 600),
            'min_child_samples': trial.suggest_int('min_child_samples', 5, 100),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
            'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
            'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
        }
        return cv_mean_f1(params)[0]

    done = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
    if done < n_trials:
        t0 = time.time()

        def _cb(st, tr):
            n_done = len([t for t in st.trials if t.state == optuna.trial.TrialState.COMPLETE])
            if n_done % 5 == 0 or n_done == n_trials:
                el = (time.time() - t0) / 60
                eta = el / max(1, n_done - done) * (n_trials - n_done)
                log(f'[{arm}] trial {n_done}/{n_trials} best={st.best_value:.4f} '
                    f'gecen={el:.1f} dk, kalan~{eta:.0f} dk')
        study.optimize(objective, n_trials=n_trials - done, callbacks=[_cb])
    best = study.best_params
    cv_mean, cv_sd = cv_mean_f1(best)

    # 3) OOF -> kalibrasyon (ECE-min) -> F1-max esik; gen-gruplu OOF
    ck3 = load_ck('calib')
    if ck3 is None:
        yv = y_train.values
        raw = oof(best, folds)

        def cal_cv(method):
            out = np.zeros(len(raw))
            for tr, va in StratifiedKFold(5, shuffle=True, random_state=SEED).split(raw.reshape(-1, 1), yv):
                if method == 'platt':
                    c = LogisticRegression().fit(raw[tr].reshape(-1, 1), yv[tr])
                    out[va] = c.predict_proba(raw[va].reshape(-1, 1))[:, 1]
                else:
                    out[va] = IsotonicRegression(out_of_bounds='clip').fit(raw[tr], yv[tr]).predict(raw[va])
            return out
        cands = {'none': raw, 'platt': cal_cv('platt'), 'isotonic': cal_cv('isotonic')}
        eces = {k: ece(yv, v) for k, v in cands.items()}
        method = min(eces, key=eces.get)
        cal = cands[method]
        thr, f1_thr = optimize_threshold(yv, cal)
        gene_raw = oof(best, list(GroupKFold(5).split(df_train, y_train, groups=ctx['groups_train'])))
        ck3 = {'calibration': method, 'ece': eces, 'threshold': float(thr), 'cv_f1_at_thr': float(f1_thr),
               'cv_mcc_at_thr': float(matthews_corrcoef(yv, (cal >= thr).astype(int))),
               'cv_auc': float(roc_auc_score(yv, cal)),
               'gene_group_f1_at_thr': float(f1_score(yv, (gene_raw >= thr).astype(int)))}
        save_ck('calib', ck3)
    pool_ex.shutdown()

    # 4) Final fit (train, ordinal -- NB54) + kalibrator (train tahminleri) + test (tek kez)
    X_tr, X_te = df_train[cols].copy(), df_test[cols].copy()
    if cats:
        enc = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
        X_tr[cats] = enc.fit_transform(X_tr[cats].astype(str).fillna('__NA__'))
        X_te[cats] = enc.transform(X_te[cats].astype(str).fillna('__NA__'))
    model = lgbm(best, threads=cores).fit(X_tr, y_train, sample_weight=sw)
    p_tr_raw, p_te_raw = model.predict_proba(X_tr)[:, 1], model.predict_proba(X_te)[:, 1]
    if ck3['calibration'] == 'isotonic':
        c = IsotonicRegression(out_of_bounds='clip').fit(p_tr_raw, y_train.values)
        p_tr, p_te = c.predict(p_tr_raw), c.predict(p_te_raw)
    elif ck3['calibration'] == 'platt':
        c = LogisticRegression().fit(p_tr_raw.reshape(-1, 1), y_train.values)
        p_tr = c.predict_proba(p_tr_raw.reshape(-1, 1))[:, 1]
        p_te = c.predict_proba(p_te_raw.reshape(-1, 1))[:, 1]
    else:
        p_tr, p_te = p_tr_raw, p_te_raw
    thr = ck3['threshold']
    pred = (p_te >= thr).astype(int)
    tm = compute_all_metrics(y_test.values, pred, p_te)
    trm = compute_all_metrics(y_train.values, (p_tr >= thr).astype(int), p_tr)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    np.save(os.path.join(work_dir, f'{arm}__test_proba.npy'), p_te)
    # Ham skor da saklanir: isotonic, train tahminine fit edilince esit-skor basamaklari uretir ve
    # kalibre skordaki AUC'yi yapay olarak dusurur (bkz. scripts/nb59_raw_auc.py). DeLong ham skorda yapilir.
    np.save(os.path.join(work_dir, f'{arm}__test_proba_raw.npy'), p_te_raw)

    # Ucuz referans: frozen hiperparametre + frozen esik (yeniden tuning yok)
    rv2 = ctx['recipe_v2']
    fixed = lgbm(rv2['optuna_params'], threads=cores).fit(X_tr, y_train, sample_weight=sw)
    iso = IsotonicRegression(out_of_bounds='clip').fit(fixed.predict_proba(X_tr)[:, 1], y_train.values)
    f1_fixed = f1_score(y_test, (iso.predict(fixed.predict_proba(X_te)[:, 1]) >= rv2['final_threshold']).astype(int))

    res = {'arm': arm, 'n_pool': len(pool), 'n_features': len(cols),
           'n_meta_in_top': len(set(cols) & ctx['meta']), 'n_freq_in_top': len(set(cols) & ctx['freq']),
           'best_params': best, 'optuna_best_cv_f1': float(study.best_value),
           'cv_f1_mean_at_0.5': cv_mean, 'cv_f1_sd_at_0.5': cv_sd, **ck3,
           'test_f1': tm['f1'], 'test_mcc': tm['mcc'], 'test_auc_roc': tm['auc_roc'], 'test_auc_pr': tm['auc_pr'],
           'test_auc_roc_raw': float(roc_auc_score(y_test, p_te_raw)),
           'test_precision': tm['precision'], 'test_recall': tm['recall'], 'test_specificity': tm['specificity'],
           'test_errors': int(fp + fn), 'cm': {'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp)},
           'train_f1': trm['f1'], 'train_test_gap': trm['f1'] - tm['f1'], 'floor_f1_test': ctx['floor_test'],
           'test_f1_fixed_frozen_params': float(f1_fixed), 'top20_features': cols[:20],
           'elapsed_min': (time.time() - t_arm) / 60, 'n_trials': n_trials, 'cores': cores,
           'smoke': len(df_train) < 10000}
    save_ck('result', res)
    log(f"[{arm}] BITTI test F1={res['test_f1']:.4f} AUC={res['test_auc_roc']:.4f} hata={res['test_errors']} "
        f"CV F1@thr={res['cv_f1_at_thr']:.4f} gen-gruplu={res['gene_group_f1_at_thr']:.4f} "
        f"thr={thr:.2f} ({res['elapsed_min']:.0f} dk)")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', required=True, choices=ARM_NAMES)
    ap.add_argument('--project-root', default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap.add_argument('--data', required=True)
    ap.add_argument('--work-dir', required=True)
    ap.add_argument('--trials', type=int, default=None)
    ap.add_argument('--cores', type=int, default=os.cpu_count())
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    os.makedirs(a.work_dir, exist_ok=True)

    def log(msg):
        print(time.strftime('%H:%M:%S'), msg, flush=True)

    ctx = setup(a.project_root, a.data, a.smoke)
    from config import TRIALS_TREE
    n_trials = a.trials or (2 if a.smoke else TRIALS_TREE)
    res = run_arm(ctx, a.arm, a.work_dir, n_trials, a.cores, log)
    print('NB59_RESULT_JSON ' + json.dumps({k: v for k, v in res.items() if k != 'top20_features'}, default=float),
          flush=True)


if __name__ == '__main__':
    main()
