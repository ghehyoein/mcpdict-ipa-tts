import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prosody import schedule
from render import Reader

r = Reader()
observations = {}
for s in [
    "kˤroŋ",
    "kroːŋ",
    "prəm",
    "mraŋ",
    "raŋ",
    "kˤɹoŋ",
    "kˤɾoŋ",
    "aɾa",
    "aɾːa",
    "aɾ",
    "ɾ̃a",
    "ɾ̥a",
    *("ɾ" + v for v in "aiouəɛɯy"),
    "kˤɻoŋ",
    "kˤoŋ",
    *("r̥" + v for v in "aiouəɛɯy"),
]:
    segments = []
    schedule(
        r,
        *r.segments(s),
        lambda ph, n, target=segments, **kw: target.append((ph, n)),
        lambda n: None,
        False,
    )
    x = r.synth(s)
    gestures = [i for i, (p, n) in enumerate(segments) if p.startswith(("r", "ɾ"))]
    if "r" not in s and "ɾ" not in s:
        assert not gestures
        observations[s] = "no contact gesture"
        continue
    (i,) = gestures
    start = sum(n for _, n in segments[:i]) * 320
    end = start + segments[i][1] * 320
    t = x[start:end]
    envelope = np.convolve(t**2, np.hanning(193) / 96, mode="same")
    db = 10 * np.log10(1e-10 + envelope)
    peaks, detail = find_peaks(-db, distance=220 if "ɾ" in s else 420, prominence=6)
    times = peaks / 16
    observations[s] = {
        "dips_ms": times.round(1).tolist(),
        "prominence_db": detail["prominences"].round(1).tolist(),
    }
    if "ɾ" in s:
        assert len(times) == 1 and abs(times[0] - len(t) / 32) < 6, observations
    else:
        assert len(times) == 3 and np.all((np.diff(times) > 30) & (np.diff(times) < 50)), observations
print(json.dumps(observations, ensure_ascii=False, indent=2))
