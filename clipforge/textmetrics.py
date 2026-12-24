"""Tiny TrueType reader: how wide a string is in a font, without Pillow or any other package.

Captions need real text widths to stay inside the Shorts/Reels safe area. libass (FFmpeg's subtitle
renderer) sizes a font so that its Windows ascent + descent equals the ASS font size, so
    width = font_size * sum(advance widths) / (usWinAscent + usWinDescent)   (+ letter spacing)
Kerning is ignored (it only makes real text a little narrower, so this errs on the safe side).
"""

from __future__ import annotations

import struct
from pathlib import Path


class FontMetrics:
    def __init__(self, path: Path):
        data = Path(path).read_bytes()
        self._data = data
        num_tables = struct.unpack(">H", data[4:6])[0]
        self._tables: dict[str, tuple[int, int]] = {}
        for i in range(num_tables):
            tag, _, off, length = struct.unpack(">4sIII", data[12 + 16 * i: 28 + 16 * i])
            self._tables[tag.decode("latin-1")] = (off, length)
        head = self._tables["head"][0]
        self.units_per_em = struct.unpack(">H", data[head + 18: head + 20])[0]
        hhea = self._tables["hhea"][0]
        asc, desc = struct.unpack(">hh", data[hhea + 4: hhea + 8])
        self.num_hmetrics = struct.unpack(">H", data[hhea + 34: hhea + 36])[0]
        self.line_units = asc - desc
        if "OS/2" in self._tables:
            os2 = self._tables["OS/2"][0]
            win_asc, win_desc = struct.unpack(">HH", data[os2 + 74: os2 + 78])
            if win_asc + win_desc:
                self.line_units = win_asc + win_desc
        self._hmtx = self._tables["hmtx"][0]
        self._cmap = self._read_cmap()

    def _read_cmap(self) -> dict[int, int]:
        data = self._data
        base = self._tables["cmap"][0]
        n = struct.unpack(">H", data[base + 2: base + 4])[0]
        best = None
        for i in range(n):
            pid, eid, off = struct.unpack(">HHI", data[base + 4 + 8 * i: base + 12 + 8 * i])
            if (pid, eid) in ((3, 10), (0, 4), (0, 6)):
                best = off
                break
            if (pid, eid) in ((3, 1), (0, 3), (0, 0)) and best is None:
                best = off
        if best is None:
            return {}
        sub = base + best
        fmt = struct.unpack(">H", data[sub: sub + 2])[0]
        out: dict[int, int] = {}
        if fmt == 4:
            segx2 = struct.unpack(">H", data[sub + 6: sub + 8])[0]
            seg = segx2 // 2
            ends = struct.unpack(f">{seg}H", data[sub + 14: sub + 14 + segx2])
            p = sub + 14 + segx2 + 2
            starts = struct.unpack(f">{seg}H", data[p: p + segx2])
            p += segx2
            deltas = struct.unpack(f">{seg}h", data[p: p + segx2])
            p += segx2
            range_off_pos = p
            ranges = struct.unpack(f">{seg}H", data[p: p + segx2])
            for k in range(seg):
                for code in range(starts[k], ends[k] + 1):
                    if code == 0xFFFF:
                        continue
                    if ranges[k] == 0:
                        gid = (code + deltas[k]) & 0xFFFF
                    else:
                        gpos = range_off_pos + 2 * k + ranges[k] + 2 * (code - starts[k])
                        gid = struct.unpack(">H", data[gpos: gpos + 2])[0]
                        if gid:
                            gid = (gid + deltas[k]) & 0xFFFF
                    if gid:
                        out[code] = gid
        elif fmt == 12:
            groups = struct.unpack(">I", data[sub + 12: sub + 16])[0]
            for g in range(groups):
                s, e, gid = struct.unpack(">III", data[sub + 16 + 12 * g: sub + 28 + 12 * g])
                for code in range(s, e + 1):
                    out[code] = gid + (code - s)
        return out

    def _advance(self, gid: int) -> int:
        idx = min(gid, self.num_hmetrics - 1)
        return struct.unpack(">H", self._data[self._hmtx + 4 * idx: self._hmtx + 4 * idx + 2])[0]

    def width(self, text: str, font_size: float, spacing: float = 0.0) -> float:
        """Width in ASS pixels of one line of text at the given ASS font size."""
        units = sum(self._advance(self._cmap.get(ord(ch), 0)) for ch in text)
        return font_size * units / self.line_units + spacing * len(text)
