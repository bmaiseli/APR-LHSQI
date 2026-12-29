"""Pair lists (reference, distorted, subjective score) for common full-reference IQA databases.

Every reader returns a pandas DataFrame with the columns
    dataset, name, refname, ref, dist, mos
where ``ref`` and ``dist`` are absolute file paths and ``mos`` is the subjective score exactly as the
database publishes it (MOS or DMOS; the evaluation tools use absolute correlations, so either works).

Command line (writes a CSV that ``python -m apr_lhsqi.evaluate_dataset`` accepts):

    python -m apr_lhsqi.datasets csiq /data/CSIQ --out csiq_pairs.csv

Supported names: live, csiq, tid2013, kadid10k, pipal, pieapp.
"""
from __future__ import annotations

import argparse
import glob
import os
import re
from typing import Dict, List, Optional

import pandas as pd

IMAGE_EXTENSIONS = ('.png', '.bmp', '.jpg', '.jpeg', '.tif', '.tiff')
COLUMNS = ['dataset', 'name', 'refname', 'ref', 'dist', 'mos']


# ----------------------------------------------------------------------------- helpers
def _walk(root: str, extensions) -> List[str]:
    if not os.path.isdir(root):
        raise FileNotFoundError(f'folder not found: {root}')
    out = []
    for folder, _, files in os.walk(root):
        if '__MACOSX' in folder:
            continue
        out += [os.path.join(folder, f) for f in files if f.lower().endswith(tuple(extensions))]
    return sorted(out)


def _index_by_name(root: str) -> Dict[str, str]:
    """Lower-case file name -> path. The first occurrence wins (paths are visited in sorted order)."""
    index: Dict[str, str] = {}
    for path in _walk(root, IMAGE_EXTENSIONS):
        index.setdefault(os.path.basename(path).lower(), path)
    return index


def _find_one(root: str, file_name: str) -> str:
    hits = [p for p in _walk(root, (os.path.splitext(file_name)[1].lower(),))
            if os.path.basename(p).lower() == file_name.lower()]
    if not hits:
        raise FileNotFoundError(f'{file_name} not found under {root}')
    return hits[0]


def _frame(rows: List[dict], dataset: str) -> pd.DataFrame:
    if not rows:
        raise ValueError(f'no image pairs found for {dataset}; check the folder layout')
    df = pd.DataFrame(rows)
    df.insert(0, 'dataset', dataset)
    return df[COLUMNS].drop_duplicates('dist').reset_index(drop=True)


# ----------------------------------------------------------------------------- readers
def live(root: str, meta: Optional[str] = None) -> pd.DataFrame:
    """LIVE release 2 with a metadata file ``LIVE.txt`` (columns dis_img_path, dis_type, ref_img_path, score).

    The paths inside LIVE.txt start with ``LIVE/``; they are resolved against the folder that
    contains LIVE.txt and, failing that, against its parent. 779 distorted images; score = DMOS.
    """
    meta = meta or _find_one(root, 'LIVE.txt')
    table = pd.read_csv(meta)
    table.columns = [c.strip() for c in table.columns]
    here = os.path.dirname(os.path.abspath(meta))
    bases = [os.path.dirname(here), here]

    def resolve(rel: str) -> str:
        rel = rel.strip().replace('\\', '/')
        candidates = [os.path.join(b, rel) for b in bases]
        candidates += [os.path.join(here, rel.split('/', 1)[1])] if '/' in rel else []
        for c in candidates:
            if os.path.exists(c):
                return os.path.abspath(c)
        raise FileNotFoundError(f'LIVE image listed in {meta} is missing: {rel}')

    rows = []
    for r in table.itertuples():
        rows.append(dict(name=r.dis_img_path.strip(), refname=os.path.basename(r.ref_img_path.strip()),
                         ref=resolve(r.ref_img_path), dist=resolve(r.dis_img_path), mos=float(r.score)))
    return _frame(rows, 'LIVE')


_CSIQ_TOKEN = {'noise': 'awgn', 'awgn': 'awgn', 'jpeg': 'jpeg', 'jpeg2000': 'jpeg2000', 'jpeg 2000': 'jpeg2000',
               'fnoise': 'fnoise', 'blur': 'blur', 'contrast': 'contrast'}


def csiq(root: str, dmos_file: Optional[str] = None) -> pd.DataFrame:
    """CSIQ: ``src_imgs`` (30 references), ``dst_imgs`` (866 distorted) and ``csiq.DMOS.xlsx``.

    Scores are read from the sheet ``all_by_image`` (columns image, dst_type, dst_lev, dmos).
    Distorted files are named ``<image>.<TYPE>.<level>.png`` (case-insensitive match).
    """
    dmos_file = dmos_file or _find_one(root, 'csiq.DMOS.xlsx')
    raw = pd.read_excel(dmos_file, sheet_name='all_by_image', header=None)
    header_row = next(i for i in range(len(raw)) if 'dst_type' in [str(v).strip() for v in raw.iloc[i].values])
    table = raw.iloc[header_row + 1:].copy()
    table.columns = [str(v).strip() for v in raw.iloc[header_row].values]
    table = table.dropna(subset=['image', 'dst_type', 'dst_lev', 'dmos'])
    files = _index_by_name(root)

    def as_name(v) -> str:
        return str(int(v)) if isinstance(v, (int, float)) and float(v).is_integer() else str(v).strip()

    rows, missing = [], []
    for r in table.itertuples():
        image = as_name(r.image)
        token = _CSIQ_TOKEN.get(str(r.dst_type).strip().lower())
        if token is None:
            raise ValueError(f'unknown CSIQ distortion type: {r.dst_type!r}')
        dist_name = f'{image}.{token}.{int(r.dst_lev)}.png'
        ref_name = f'{image}.png'
        if dist_name.lower() not in files or ref_name.lower() not in files:
            missing.append(dist_name)
            continue
        rows.append(dict(name=os.path.basename(files[dist_name.lower()]), refname=ref_name,
                         ref=files[ref_name.lower()], dist=files[dist_name.lower()], mos=float(r.dmos)))
    if missing:
        print(f'CSIQ: {len(missing)} listed image(s) not found on disk, e.g. {missing[:3]}')
    return _frame(rows, 'CSIQ')


def tid2013(root: str) -> pd.DataFrame:
    """TID2013: ``mos_with_names.txt`` plus the reference (I01.BMP ...) and distorted (i01_01_1.bmp ...) images."""
    mos_file = _find_one(root, 'mos_with_names.txt')
    files = _index_by_name(root)
    rows = []
    with open(mos_file, encoding='latin-1') as fh:
        for line in fh:
            parts = line.split()
            if len(parts) != 2:
                continue
            name = parts[1].strip()
            ref_name = 'i' + name[1:3] + '.bmp'
            rows.append(dict(name=name, refname=ref_name.upper(), ref=files[ref_name],
                             dist=files[name.lower()], mos=float(parts[0])))
    return _frame(rows, 'TID2013')


def kadid10k(root: str) -> pd.DataFrame:
    """KADID-10k: ``dmos.csv`` (columns dist_img, ref_img, dmos) and the ``images`` folder."""
    table = pd.read_csv(_find_one(root, 'dmos.csv'))
    files = _index_by_name(root)
    rows = [dict(name=r.dist_img, refname=r.ref_img, ref=files[r.ref_img.lower()],
                 dist=files[r.dist_img.lower()], mos=float(r.dmos)) for r in table.itertuples()]
    return _frame(rows, 'KADID-10k')


def pipal(root: str) -> pd.DataFrame:
    """PIPAL training set: label files with lines ``A0001_00_00.bmp,1464.4`` and the image folders."""
    files = _index_by_name(root)
    rows = []
    for label in _walk(root, ('.txt',)):
        with open(label, encoding='latin-1') as fh:
            for line in fh:
                parts = line.strip().split(',')
                if len(parts) < 2 or not re.match(r'^[A-Za-z]\d+_\d+_\d+\.bmp$', parts[0].strip()):
                    continue
                name = parts[0].strip()
                ref_name = name.split('_')[0] + '.bmp'
                if name.lower() in files and ref_name.lower() in files:
                    rows.append(dict(name=name, refname=ref_name, ref=files[ref_name.lower()],
                                     dist=files[name.lower()], mos=float(parts[1])))
    return _frame(rows, 'PIPAL')


def pieapp(root: str, split: str = 'test') -> pd.DataFrame:
    """PieAPP test set: ``labels/test/ref_*_per_image_score.csv`` (reference, distorted, score).

    40 references x 15 distorted images. The score is a perceptual error (higher = worse).
    Only the test split has per-image scores; the train and validation splits are pairwise.
    """
    if split != 'test':
        raise ValueError('only the PieAPP test split provides per-image scores')
    label_files = [p for p in _walk(root, ('.csv',)) if p.lower().endswith('_per_image_score.csv')]
    refs = {os.path.basename(p).lower(): p for p in _walk(root, IMAGE_EXTENSIONS)
            if os.path.basename(p).lower().startswith('ref_')}
    dists = {os.path.basename(p).lower(): p for p in _walk(root, IMAGE_EXTENSIONS)
             if os.path.basename(p).lower().startswith('distort_')}
    rows = []
    for label in label_files:
        table = pd.read_csv(label, header=0, names=['ref', 'dist', 'score'], skipinitialspace=True)
        for r in table.itertuples():
            ref_name, dist_name = str(r.ref).strip(), str(r.dist).strip()
            if ref_name.lower() == dist_name.lower():
                continue                                    # the reference itself (score 0)
            rows.append(dict(name=dist_name, refname=ref_name, ref=refs[ref_name.lower()],
                             dist=dists[dist_name.lower()], mos=float(r.score)))
    return _frame(rows, 'PieAPP')


READERS = {'live': live, 'csiq': csiq, 'tid2013': tid2013, 'kadid10k': kadid10k, 'pipal': pipal, 'pieapp': pieapp}


def load(name: str, root: str) -> pd.DataFrame:
    """Pair list of a supported database, e.g. ``load('csiq', '/data/CSIQ')``."""
    key = name.lower().replace('-', '').replace('_', '')
    if key not in READERS:
        raise ValueError(f'unknown dataset {name!r}; choose from {sorted(READERS)}')
    return READERS[key](root)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='Write the pair list (ref, dist, mos) of an IQA database as CSV.')
    parser.add_argument('dataset', choices=sorted(READERS))
    parser.add_argument('root', help='folder that contains the extracted database')
    parser.add_argument('--out', default=None, help='output CSV (default: <dataset>_pairs.csv)')
    args = parser.parse_args(argv)
    pairs = load(args.dataset, args.root)
    out = args.out or f'{args.dataset}_pairs.csv'
    pairs.to_csv(out, index=False)
    print(f'{args.dataset}: {len(pairs)} pairs, {pairs.refname.nunique()} reference images -> {out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
