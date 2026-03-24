"""Audit Twins dataset feature structure."""
import pandas as pd
import numpy as np

df = pd.read_csv('data/twins/twins_X.csv', index_col=0)
print(f'Total columns: {len(df.columns)}')
print(f'Columns: {list(df.columns)}')
print()

# Suspicious: ID columns
for col in ['infant_id_0', 'infant_id_1']:
    print(f'{col}: nunique={df[col].nunique()}, range=[{df[col].min()}, {df[col].max()}]')
print()

# Birth order
for col in ['bord_0', 'bord_1', 'dlivord_min', 'dtotord_min']:
    print(f'{col}: value_counts=\n{df[col].value_counts().head(5)}')
    print()

# CEVAE paper uses 30 features — the standard selection excludes IDs
# Reference: https://github.com/AMLab-Amsterdam/CEVAE/blob/master/datasets/TWINS/ReadmeTwins
CEVAE_EXCLUDE = ['infant_id_0', 'infant_id_1', 'brstate_reg', 'stoccfipb_reg', 'mplbir_reg']
print('Columns that CEVAE likely excludes (IDs + regional duplicates):')
for c in CEVAE_EXCLUDE:
    present = c in df.columns
    print(f'  {c}: {"IN our data" if present else "not present"}')

print()
print(f'Features after CEVAE exclusions: {len(df.columns) - sum(c in df.columns for c in CEVAE_EXCLUDE)}')
