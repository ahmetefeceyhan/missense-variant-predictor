import sys, numpy as np, pandas as pd
sys.path.insert(0, '/Users/tefe/teknofest_model/teknofest_model')
from src import columns_63k as C63
from sklearn.metrics import roc_auc_score
pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 160)
COLS = ['gwas_catalog__pmid','dbsnp__rsid','mutpred1__external_protein_id','gwas_catalog__all_annots',
        'gwas_catalog__init_samp','gwas_catalog__disease','gwas_catalog__or_beta','genehancer__target_genes',
        'eve__all_annotations','gmvp__all_annotations','metarnn__all_annotations','gwas_catalog__pval',
        'cancer_hotspots__samples']
f = pd.read_parquet('data/63k_genis/full_63k.parquet', columns=['clinvar__sig','base__so','base__hugo','gnomad4__af','gnomad__af']+COLS)
f['Label'] = f['clinvar__sig'].map(C63.derive_label)
m = f[(f.base__so=='MIS') & f.Label.notna()].copy()
y = m.Label.astype(int)
print('n', len(m))
for c in COLS:
    s = m[c]
    pres = s.notna() & (s.astype(str).str.strip().isin(['','nan','None'])==False)
    p1 = pres[y==1].mean(); p0 = pres[y==0].mean()
    auc_pres = roc_auc_score(y, pres.astype(int)) if pres.nunique()>1 else np.nan
    prev_present = y[pres].mean() if pres.any() else np.nan
    print(f'\n### {c}: present {pres.mean():.3f} | present|P={p1:.3f} present|B={p0:.3f} | patho rate among present={prev_present:.3f} | AUC(presence)={auc_pres:.3f} | nunique={s[pres].nunique()}')
    print('   samples:', [str(v)[:110] for v in s[pres].sample(min(3, pres.sum()), random_state=1).tolist()])
