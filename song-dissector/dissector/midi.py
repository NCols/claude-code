"""MIDI export with a real tempo map (one tempo event per beat), so files line up with the audio
in any DAW even when the tempo drifts. Two flavours per part: raw timing and grid-quantised."""
from __future__ import annotations

import numpy as np

PPQ = 480


class TempoMap:
    def __init__(self, beats: list[float] | np.ndarray):
        b = np.asarray(beats, dtype=float)
        if len(b) < 2:
            b = np.array([0.0, 0.5])
        # make sure beat 0 sits at t=0 by extrapolating backwards
        p = b[1] - b[0]
        pre = []
        t = b[0]
        while t > 1e-6:
            t -= p
            pre.insert(0, t)
        b = np.concatenate([pre, b])
        self.offset = -b[0] if b[0] < 0 else 0.0  # leading silence shift (ticks start at first beat)
        self.beats = b

    def ticks(self, t: float | np.ndarray) -> np.ndarray:
        b = self.beats
        idx = np.arange(len(b), dtype=float)
        tt = np.asarray(t, dtype=float)
        # extrapolate linearly beyond the grid
        k = np.interp(tt, b, idx, left=np.nan, right=np.nan)
        lo = tt < b[0]
        hi = tt > b[-1]
        k = np.where(lo, (tt - b[0]) / (b[1] - b[0]), k)
        k = np.where(hi, len(b) - 1 + (tt - b[-1]) / (b[-1] - b[-2]), k)
        return np.round(k * PPQ).astype(int)

    def tempo_events(self):
        """(tick, microseconds per beat) for every beat."""
        out = []
        for i in range(len(self.beats) - 1):
            out.append((i * PPQ, int(round((self.beats[i + 1] - self.beats[i]) * 1e6))))
        return out


def write_midi(path, beats, tracks: list[dict], quantize_grid: np.ndarray | None = None, meter: int = 4) -> None:
    """tracks: [{name, channel, program, notes: [(start_s, end_s, pitch, velocity 1-127)]}].
    If quantize_grid (seconds) is given, note starts snap to it and lengths keep their grid span."""
    import mido

    tm = TempoMap(beats)
    mf = mido.MidiFile(ticks_per_beat=PPQ, type=1)
    conductor = mido.MidiTrack()
    conductor.append(mido.MetaMessage("time_signature", numerator=meter, denominator=4, time=0))
    last = 0
    for tick, us in tm.tempo_events():
        conductor.append(mido.MetaMessage("set_tempo", tempo=us, time=tick - last))
        last = tick
    mf.tracks.append(conductor)
    for tr in tracks:
        mt = mido.MidiTrack()
        mt.append(mido.MetaMessage("track_name", name=tr["name"], time=0))
        ch = tr.get("channel", 0)
        if tr.get("program") is not None and ch != 9:
            mt.append(mido.Message("program_change", program=tr["program"], channel=ch, time=0))
        evs = []
        for s, e, p, v in tr["notes"]:
            if quantize_grid is not None and len(quantize_grid) > 1:
                i = int(np.argmin(np.abs(quantize_grid - s)))
                j = max(i + 1, int(np.argmin(np.abs(quantize_grid - e))))
                s = quantize_grid[i]
                e = quantize_grid[min(j, len(quantize_grid) - 1)] if j < len(quantize_grid) else e
            ts, te = tm.ticks(s), tm.ticks(e)
            te = max(te, ts + 10)
            if ts < 0:
                continue
            evs.append((int(ts), 1, int(p), int(np.clip(v, 1, 127))))
            evs.append((int(te), 0, int(p), 0))
        evs.sort(key=lambda x: (x[0], x[1]))
        last = 0
        for tick, on, p, v in evs:
            mt.append(mido.Message("note_on" if on else "note_off", note=p, velocity=v if on else 0, channel=ch, time=tick - last))
            last = tick
        mf.tracks.append(mt)
    mf.save(str(path))
