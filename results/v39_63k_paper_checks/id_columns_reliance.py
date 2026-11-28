import sys, json, subprocess, numpy as np, pandas as pd, joblib
sys.path.insert(0, '/Users/tefe/teknofest_model/teknofest_model')
from src import columns_63k as C63
from sklearn.model_selection import train_test_split
COLS = ['gwas_catalog__pmid','dbsnp__rsid','mutpred1__external_protein_id','gwas_catalog__all_annots',
        'gwas_catalog__init_samp','gwas_catalog__disease','gwas_catalog__or_beta','genehancer__target_genes',
        'eve__all_annotations','gmvp__all_annotations','metarnn__all_annotations','gwas_catalog__pval',
        'cancer_hotspots__samples']
# pre-dedup missense table, same row order as NB50 pre-dedup parquet (full_63k MIS + labeled)
f = pd.read_parquet('data/63k_genis/full_63k.parquet', columns=['clinvar__sig','base__so','mutpred1__mutpred_general_score','eve__score']+COLS)
f['Label'] = f['clinvar__sig'].map(C63.derive_label)
m = f[(f.base__so=='MIS') & f.Label.notna()].reset_index(drop=True)
y = m.Label.astype(int)
tr, te = train_test_split(np.arange(len(m)), test_size=0.2, stratify=y, random_state=42)
print('split', len(tr), len(te))
print('\ncol | test non-missing | of those seen in train')
for c in COLS:
    s = m[c].astype(str)
    trv = set(s.iloc[tr][m[c].iloc[tr].notna()])
    nm = m[c].iloc[te].notna()
    seen = s.iloc[te][nm].isin(trv).mean() if nm.any() else np.nan
    print(f'{c:32s} {nm.mean():6.3f}   {seen:6.3f}')
print('\nmutpred1 score present == protein id present:', (m['mutpred1__mutpred_general_score'].notna() == m['mutpred1__external_protein_id'].notna()).mean())
print('eve score present == eve all_annotations present:', (m['eve__score'].notna() == m['eve__all_annotations'].notna()).mean())
# importance in the saved final model (HEAD; same feature list as the paper's model)
mod = joblib.load('models/v31_63k/nb54_final_lgbm_model.joblib')
b = mod.booster_
imp = pd.Series(b.feature_importance('gain'), index=b.feature_name()).sort_values(ascending=False)
rank = imp.rank(ascending=False).astype(int)
tot = imp.sum()
print('\nfinal model gain share / rank (of 200):')
for c in COLS:
    print(f'{c:32s} share={imp[c]/tot:7.4%} rank={rank[c]}')
print('sum share of 13 cols:', f'{imp[COLS].sum()/tot:.3%}')
