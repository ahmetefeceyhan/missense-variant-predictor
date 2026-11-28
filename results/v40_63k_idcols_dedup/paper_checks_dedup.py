"""Makale v6 -> v7: dedup (60,961) uzerinde modelden bagimsiz sayilar.
Table 1 univariate AUC (all/newest/rare), Sec 4.2 etiket/review sayilari, Sec 5.6 AF sayimlari,
Sec 5.6 DITTO ID-quintile AUC (tum etiketli missense). Dedup kurali NB50 Cell 6b ile ayni
(chrom+pos+ref+alt, keep='first', missense+etiketli satirlar uzerinde)."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, '/Users/tefe/teknofest_model/teknofest_model')
from src import columns_63k as C63
from sklearn.metrics import roc_auc_score

SC = ['alphamissense__am_pathogenicity', 'revel__score', 'clinpred__score', 'metarnn__score', 'ditto__score']
KEY = [C63.CHROM_COL, C63.POS_COL, C63.REF_COL, C63.ALT_COL]
cols = ['clinvar__sig', 'clinvar__id', 'clinvar__rev_stat', 'base__so', 'gnomad4__af', 'gnomad__af',
        'allofus250k__gvs_max_af'] + SC + KEY
f = pd.read_parquet('/Users/tefe/teknofest_model/teknofest_model/data/63k_genis/full_63k.parquet', columns=cols)
f['Label'] = f['clinvar__sig'].astype(str).map(C63.derive_label)
m = f[(f.base__so == 'MIS') & f.Label.notna()].copy()
n_pre = len(m)
m = m.drop_duplicates(subset=KEY, keep='first').reset_index(drop=True)
print(f'labeled missense: {n_pre} -> dedup {len(m)}; n_patho={int(m.Label.sum())} prev={m.Label.mean():.4f} '
      f'floor={C63.floor_f1(m.Label.mean()):.4f}')

print('\nSec 4.2 clinvar__sig dagilimi (dedup missense):')
print(m['clinvar__sig'].astype(str).value_counts().head(12).to_string())
print('\nSec 4.2 review status (dedup missense):')
print(m['clinvar__rev_stat'].astype(str).value_counts().to_string())

m['id'] = pd.to_numeric(m['clinvar__id'], errors='coerce')
for c in ['gnomad4__af', 'gnomad__af', 'allofus250k__gvs_max_af']:
    m[c] = pd.to_numeric(m[c], errors='coerce')


def auc(d, s):
    v = d[s].notna()
    return roc_auc_score(d.loc[v, 'Label'], d.loc[v, s]) if d.loc[v, 'Label'].nunique() == 2 else np.nan


newest = m[m.id >= 3.5e6]
g4_absent = m.gnomad4__af.isna() | (m.gnomad4__af == 0)
aou = m['allofus250k__gvs_max_af']
rare = m[g4_absent & ((aou < 1e-4) | aou.isna())]
print('\nTable 1 univariate AUC')
print('ALL    n=', len(m), {s.split('__')[0]: round(auc(m, s), 4) for s in SC})
print('newest n=', len(newest), 'p=', round(newest.Label.mean(), 3), {s.split('__')[0]: round(auc(newest, s), 4) for s in SC})
print('rare   n=', len(rare), 'p=', round(rare.Label.mean(), 3), {s.split('__')[0]: round(auc(rare, s), 4) for s in SC})

q = m.dropna(subset=['id']).copy()
q['quintile'] = pd.qcut(q['id'], 5, labels=False)
qa = q.groupby('quintile').apply(lambda g: auc(g, 'ditto__score'))
print('\nDITTO AUC by ClinVar variation-ID quintile (all labelled missense):', qa.round(4).to_dict())

for c in ['gnomad4__af', 'gnomad__af']:
    s = m[m[c] >= 0.01]
    print(f'\n{c} >= 0.01: n={len(s)} pathogenic={int(s.Label.sum())}')
