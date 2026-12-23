"""Shared pieces of the dataset prep: split names, .npz cache I/O and the process pool helpers.

Failure is a value: per-image work returns a status and the prep functions count failures instead of raising,
so one corrupt JPEG never stops a multi-hour prep run.
"""
from __future__ import annotations

import contextlib
import os
import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np


SPLIT_NAMES = ('train', 'val', 'test')


# --------------------------------------------------------------------------------------
# Cache I/O
# --------------------------------------------------------------------------------------

def save_npz(path, **arrays) -> None:
    """np.savez_compressed with parent folders created. uint8 images compress well."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez_compressed(path, **arrays)


def load_npz(path) -> dict:
    """Load every array of an .npz into a plain dict (no pickle: str arrays are numpy unicode)."""
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


# --------------------------------------------------------------------------------------
# Prep (main.py prep)
# --------------------------------------------------------------------------------------

def _image_seed(seed: int, image_id: str) -> list[int]:
    """Per-image RNG seed from the global seed and the id, so results do not depend on worker order."""
    return [int(seed), zlib.crc32(image_id.encode())]


def _pool(workers: int | None):
    """One process pool for the whole prep (spawning costs seconds per pool on macOS).

    workers=0 gives a null context: jobs then run in-process, which is what tests and debugging
    want. None = all cores but one.
    """
    if workers is None:
        workers = max(1, (os.cpu_count() or 2) - 1)
    return contextlib.nullcontext(None) if workers == 0 else ProcessPoolExecutor(workers)


def _run_jobs(fn, jobs: list, ex) -> list:
    """Map fn over jobs on executor `ex` (None = serial), results in job order."""
    if ex is None or len(jobs) <= 1:
        return [fn(j) for j in jobs]
    chunk = max(1, len(jobs) // (8 * (os.cpu_count() or 2)))
    return list(ex.map(fn, jobs, chunksize=chunk))
