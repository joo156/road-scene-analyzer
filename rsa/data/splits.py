"""Fixed train / val / test splits, grouped so related frames never sit in different splits.

GroupShuffleSplit by clip or recording block (TuSimple) or by image (BDD100K); one image_id per line in
splits/<prefix>_{train,val,test}.txt.
"""
from __future__ import annotations

import os
import re

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from .common import SPLIT_NAMES


# --------------------------------------------------------------------------------------
# Splits
# --------------------------------------------------------------------------------------

def _group_split(idx: np.ndarray, groups: np.ndarray, test_size: float, seed: int):
    """One GroupShuffleSplit of `idx` -> (keep_idx, held_idx); all groups intact."""
    if test_size <= 0 or idx.size == 0:
        return idx, idx[:0]
    if test_size >= 1:
        return idx[:0], idx
    if np.unique(groups).size < 2:     # cannot split a single group; keep it on the larger side
        return idx, idx[:0]
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    keep, held = next(gss.split(idx, groups=groups))
    return idx[keep], idx[held]


def _natural_key(name: str) -> list:
    """Sort key that compares digit runs as numbers: '9_0' < '10_0', '6040' < '10060'.

    TuSimple clip names are plain integers in some drives and long timestamps with a '_<n>' suffix
    in others; a plain string sort would interleave them wrongly ('10060' < '6040').
    """
    return [(0, int(t), '') if t.isdigit() else (1, 0, t) for t in re.split(r'(\d+)', name) if t]


def tusimple_groups(df: pd.DataFrame, block_size: int) -> pd.Series:
    """Recording groups for TuSimple: contiguous blocks of clips within one drive folder.

    Input: df with clip_id ('clips/<drive>/<clip>') and drive_id ('clips/<drive>'), block_size.
    Output: Series (aligned with df) of group ids f'{drive_id}/{block_index}'.
    Why: only one frame per clip is labeled, so grouping by clip is grouping by image, and
    neighbouring clips of one drive are seconds apart (near-duplicate scenes). Sorting clips by
    name (numeric-aware) within each drive and cutting runs of block_size makes each group a
    stretch of road; leakage can remain only between the two clips at a block boundary.
    ASSUMPTION to verify on the real data: clip names sort in recording order within a drive.
    """
    out = pd.Series(index=df.index, dtype=object)
    for drive, sub in df.groupby('drive_id'):
        clips = sorted(sub['clip_id'].unique(), key=lambda c: _natural_key(os.path.basename(c)))
        block = {c: i // int(block_size) for i, c in enumerate(clips)}
        out.loc[sub.index] = [f'{drive}/{block[c]}' for c in sub['clip_id']]
    return out


def make_splits(df, group_col, seed, fracs=(0.7, 0.15, 0.15)) -> dict[str, list[str]]:
    """Split image ids into train/val/test so that no group spans two splits.

    Inputs: df with columns image_id and `group_col` (clip or video id), seed, fracs
    (train, val, test), any of which may be 0. Fractions are fractions of GROUPS (that is what
    GroupShuffleSplit controls), so image fractions are approximate when groups differ in size.
    Output: {'train': [...], 'val': [...], 'test': [...]} sorted image_id lists.
    Two GroupShuffleSplit calls: first carve off test, then split the rest into train/val.
    """
    f = np.asarray(fracs, np.float64)
    f = f / f.sum()
    idx = np.arange(len(df))
    groups = df[group_col].to_numpy()
    rest, test = _group_split(idx, groups, f[2], seed)
    rem = f[0] + f[1]
    val_size = f[1] / rem if rem > 0 else 0.0
    train, val = _group_split(rest, groups[rest], val_size, seed + 1)
    ids = df['image_id'].to_numpy()
    return {name: sorted(ids[part].tolist()) for name, part in
            (('train', train), ('val', val), ('test', test))}


def write_splits(splits: dict, out_dir: str, prefix: str) -> list[str]:
    """Write `{out_dir}/{prefix}_{split}.txt`, one image_id per line. Returns written paths."""
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for name, ids in splits.items():
        p = os.path.join(out_dir, f'{prefix}_{name}.txt')
        with open(p, 'w') as fh:
            fh.write(''.join(f'{i}\n' for i in ids))
        paths.append(p)
    return paths


def read_splits(out_dir: str, prefix: str) -> dict:
    """Read the split lists written by `write_splits`; a missing file gives an empty list."""
    out = {}
    for name in SPLIT_NAMES:
        p = os.path.join(out_dir, f'{prefix}_{name}.txt')
        if os.path.isfile(p):
            with open(p) as fh:
                out[name] = [line.strip() for line in fh if line.strip()]
        else:
            out[name] = []
    return out
