import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from render import Reader


def estimate(x, position):
    center = round(len(x) * position)
    w = x[center - 320 : center + 320]
    w = w - w.mean()
    ac = np.correlate(w, w, mode="full")[len(w) - 1 :]
    lag = 50 + np.argmax(ac[50:150])
    return round(16000 / lag, 1), round(float(ac[lag] / ac[0]), 3)


r = Reader()
writer = csv.writer(sys.stdout, delimiter="\t")
writer.writerow(["ipa", "f0_20", "f0_50", "f0_80", "min_correlation"])
for vowel in ["a", "i", "ʅ", "ʯ", "ɿ", "ʮ", "ŋ̍", "ᴇ"]:
    for tone in ["11", "55", "51", "15"]:
        x = r.synth(vowel + tone, hz=190)
        points = [estimate(x, k) for k in [0.2, 0.5, 0.8]]
        (lo, mid, hi), confidence = zip(*points)
        writer.writerow([vowel + tone, lo, mid, hi, min(confidence)])
        if tone in ("11", "55"):
            target = 190 * 2 ** ((int(tone[0]) - 3) / 6)
            assert max(abs(v - target) for v in (lo, mid, hi)) < 5
        elif tone == "51":
            assert lo > mid > hi
        else:
            assert lo < mid < hi
