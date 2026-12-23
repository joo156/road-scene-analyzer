"""Move an MP4's index ("moov" atom) in front of its media data, so browsers can start playback at once.

cv2.VideoWriter writes the moov atom AFTER the media data (mdat). A browser must then fetch the end of the file
before it can play, so pressing play on a streamed clip appears to do nothing until the user drags the timeline
(seen in Safari with the GUI's sample and annotated videos). This is the "qt-faststart" remux: no frame is
decoded or re-encoded. The moov atom moves to just after "ftyp"; every atom after it shifts by len(moov), so all
chunk offsets in the stco (32-bit) / co64 (64-bit) tables inside moov are increased by that amount.

Pure Python (no ffmpeg on this machine). Usage: faststart(path) -> True if the file was rewritten.
"""
from __future__ import annotations

import os
import struct

# Atoms that only contain other atoms on the path from moov to the chunk-offset tables.
_CONTAINERS = {b'moov', b'trak', b'mdia', b'minf', b'stbl', b'edts', b'dinf', b'mvex', b'moof', b'traf'}


def _atoms(buf: bytes, start: int = 0, end: int | None = None):
    """Yield (type, offset, header_size, size) for the atoms in buf[start:end]."""
    end = len(buf) if end is None else end
    pos = start
    while pos + 8 <= end:
        size, typ = struct.unpack('>I4s', buf[pos:pos + 8])
        hdr = 8
        if size == 1:
            size = struct.unpack('>Q', buf[pos + 8:pos + 16])[0]
            hdr = 16
        elif size == 0:
            size = end - pos
        if size < hdr or pos + size > end:
            raise ValueError(f'corrupt atom {typ!r} at {pos}')
        yield typ, pos, hdr, size
        pos += size


def _top_level(path: str):
    """[(type, offset, size)] of the top-level atoms, read from the file headers only."""
    out, pos, total = [], 0, os.path.getsize(path)
    with open(path, 'rb') as f:
        while pos + 8 <= total:
            f.seek(pos)
            size, typ = struct.unpack('>I4s', f.read(8))
            if size == 1:
                size = struct.unpack('>Q', f.read(8))[0]
            elif size == 0:
                size = total - pos
            if size < 8 or pos + size > total:
                raise ValueError(f'corrupt top-level atom {typ!r} at {pos}')
            out.append((typ, pos, size))
            pos += size
    return out


def _shift_offsets(moov: bytearray, delta: int, start: int = 0, end: int | None = None) -> None:
    """Add delta to every entry of the stco / co64 tables inside moov (in place)."""
    for typ, pos, hdr, size in _atoms(moov, start, end):
        body = pos + hdr
        if typ in _CONTAINERS:
            _shift_offsets(moov, delta, body, pos + size)
        elif typ in (b'stco', b'co64'):
            n = struct.unpack('>I', moov[body + 4:body + 8])[0]           # after version(1) + flags(3)
            fmt, width = ('>I', 4) if typ == b'stco' else ('>Q', 8)
            for i in range(n):
                at = body + 8 + i * width
                value = struct.unpack(fmt, moov[at:at + width])[0] + delta
                if typ == b'stco' and value > 0xFFFFFFFF:
                    raise OverflowError('32-bit chunk offset overflow; file left unchanged')
                moov[at:at + width] = struct.pack(fmt, value)


def is_faststart(path: str) -> bool:
    """True when the moov atom comes before the first mdat atom (or there is no mdat)."""
    order = [t for t, _, _ in _top_level(path)]
    if b'moov' not in order:
        return False
    return b'mdat' not in order or order.index(b'moov') < order.index(b'mdat')


def faststart(path: str) -> bool:
    """Rewrite path with moov right after ftyp. Returns True if rewritten, False if it was already fast-start
    or has no moov / mdat. Writes to a temporary file and replaces the original only when complete."""
    top = _top_level(path)
    types = [t for t, _, _ in top]
    if b'moov' not in types or b'mdat' not in types or types.index(b'moov') < types.index(b'mdat'):
        return False
    with open(path, 'rb') as f:
        _, moov_off, moov_size = top[types.index(b'moov')]
        f.seek(moov_off)
        moov = bytearray(f.read(moov_size))
        _shift_offsets(moov, moov_size, 8 if struct.unpack('>I', moov[:4])[0] != 1 else 16)
        tmp = path + '.faststart.tmp'
        with open(tmp, 'wb') as out:
            for typ, off, size in top:
                if typ == b'moov':
                    continue
                f.seek(off)
                out.write(f.read(size))
                if typ == b'ftyp':
                    out.write(moov)
    if b'ftyp' not in types:                       # no ftyp: put moov first (rare; cv2 always writes ftyp)
        with open(tmp, 'rb') as src, open(tmp + '2', 'wb') as dst:
            dst.write(moov)
            dst.write(src.read())
        os.replace(tmp + '2', tmp)
    os.replace(tmp, path)
    return True
