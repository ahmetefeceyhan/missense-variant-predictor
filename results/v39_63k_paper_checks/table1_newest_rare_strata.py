import sys, numpy as np, pandas as pd
sys.path.insert(0, '/Users/tefe/teknofest_model/teknofest_model')
from src import columns_63k as C63
from sklearn.metrics import roc_auc_score
SC = ['alphamissense__am_pathogenicity','revel__score','clinpred__score','metarnn__score','ditto__score']
cols = ['clinvar__sig','clinvar__id','base__so','gnomad4__af','allofus250k__gvs_max_af'] + SC
f = pd.read_parquet('data/63k_genis/full_63k.parquet', columns=cols)
f['Label'] = f['clinvar__sig'].map(C63.derive_label)
m = f[(f.base__so == 'MIS') & f.Label.notna()].copy()
print('labeled missense n =', len(m), 'prev =', round(m.Label.mean(), 4))
m['id'] = pd.to_numeric(m['clinvar__id'], errors='coerce')
for c in ['gnomad4__af','allofus250k__gvs_max_af']:
    m[c] = pd.to_numeric(m[c], errors='coerce')
def auc(d, s):
    v = d[s].notna()
    return roc_auc_score(d.loc[v,'Label'], d.loc[v,s]) if d.loc[v,'Label'].nunique()==2 else np.nan
newest = m[m.id >= 3.5e6]
g4_absent = m.gnomad4__af.isna() | (m.gnomad4__af == 0)
aou = m['allofus250k__gvs_max_af']
defs = {
 'rare A: g4 absent & AoU<1e-4 (NaN excluded)': g4_absent & (aou < 1e-4),
 'rare B: g4 absent & (AoU<1e-4 or NaN)':      g4_absent & ((aou < 1e-4) | aou.isna()),
 'rare C: g4 NaN only & AoU<1e-4':             m.gnomad4__af.isna() & (aou < 1e-4),
 'rare D: g4 NaN only & (AoU<1e-4 or NaN)':    m.gnomad4__af.isna() & ((aou < 1e-4) | aou.isna()),
}
print('ALL     ', {s.split('__')[0]: round(auc(m, s), 4) for s in SC})
print('newest n=', len(newest), 'prev', round(newest.Label.mean(),3), {s.split('__')[0]: round(auc(newest, s), 4) for s in SC})
for k, mask in defs.items():
    r = m[mask]
    print(k, 'n=', len(r), 'p=', round(r.Label.mean(),3), {s.split('__')[0]: round(auc(r, s), 4) for s in SC})
