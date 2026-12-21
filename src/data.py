"""Load official splits, audit and remove overlapping/duplicate normalized text."""
import pandas as pd
from .config import DATASET, SUBSET, DATA, LABELS, ensure_dirs
from .preprocessing import normalized, write_json, read_json, digest

def clean_splits(raw):
    seen = set(); clean = {}; audit = []
    for split in ('train','validation','test'):
        df = raw[split].copy()[['text','label']]
        before = len(df)
        df = df.dropna(subset=['text','label']).copy()
        df = df[df.label.isin(range(len(LABELS)))].copy()
        df['key'] = df.text.map(normalized)
        df = df[df.key.ne('')].copy()
        invalid = before-len(df)
        # Conflicting labels within a split are excluded rather than relabelled.
        conflict = df.groupby('key').label.nunique(); bad = set(conflict[conflict>1].index)
        old=len(df); df=df[~df.key.isin(bad)].copy(); conflicts=old-len(df)
        old=len(df); df=df.drop_duplicates('key'); duplicates=old-len(df)
        old=len(df); df=df[~df.key.isin(seen)].copy(); overlap=old-len(df)
        seen.update(df.key); df=df[['text','label']].reset_index(drop=True); df.label=df.label.astype(int)
        if not len(df) or set(df.label)!=set(range(len(LABELS))): raise ValueError(f'{split}: missing required class')
        clean[split]=df
        audit.append(dict(split=split,original=before,invalid=invalid,conflicts=conflicts,duplicates=duplicates,cross_split_overlap=overlap,retained=len(df)))
    return clean, audit

def load_data(refresh=False):
    ensure_dirs(); path=DATA/'manifest.json'
    if not refresh and path.exists():
        manifest=read_json(path)
        frames={s:pd.read_csv(DATA/f'{s}.csv',keep_default_na=False) for s in ('train','validation','test')}
        if digest({s:df.to_dict('records') for s,df in frames.items()})!=manifest['fingerprint']:
            raise RuntimeError('Cached data changed. Run python main.py prepare --refresh.')
        return frames, manifest
    from datasets import load_dataset
    ds=load_dataset(DATASET,SUBSET)
    for s in ('train','validation','test'):
        if ds[s].features['label'].names != LABELS: raise ValueError('Unexpected class mapping')
    frames,audit=clean_splits({s:ds[s].to_pandas() for s in ('train','validation','test')})
    for s,df in frames.items(): df.to_csv(DATA/f'{s}.csv',index=False)
    manifest={'dataset':DATASET,'subset':SUBSET,'audit':audit,'fingerprint':digest({s:df.to_dict('records') for s,df in frames.items()})}
    write_json(path,manifest); return frames,manifest
