import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mcpdict import Reader, readings
from prosody import creak_windows, tone_pair

r = Reader()


def estimate(x, position):
    center = round(len(x) * position)
    w = x[center - 288 : center + 288].astype(float)
    w -= w.mean()
    corr = np.correlate(w, w, mode="full")[len(w) - 1 :]
    return 16000 / (49 + np.argmax(corr[49:164]))


for raw, a, b in [
    ("35/24", "35", "24"),
    ("5-512", "5", "512"),
    ("-5", "", "5"),
    ("61", "61", ""),
    ("405", "405", ""),
    ("", "", ""),
]:
    assert tone_pair(raw) == (a, b)
    (item,) = readings("測試", "ma7", {"7": [raw, "", "", "", ""]})
    assert (item.contour, item.sandhi) == (a, b)
    for change in [True, False]:
        expected = "ma" + (b if change and b else a)
        assert item.pronunciation(change) == expected
        x = r.synth(expected)
        assert np.array_equal(x, item.audio(r, sandhi=change))
        assert np.array_equal(x, r.synth("ma" + raw, sandhi=change))
        assert np.array_equal(x, item.audio(r, raw, sandhi=change))

assert np.array_equal(r.synth("a³⁵/²⁴ a5-512 a-5", sandhi=True), r.synth("a24 a512 a5"))
assert np.array_equal(r.synth("C.raŋ35/24", sandhi=True), r.synth("raŋ24"))
assert np.array_equal(r.synth("kˤroŋ", sandhi=True), r.synth("kˤroŋ"))
(a,) = readings("揚州", "ma1ma2", {"1": ["35/24", "", "", "", ""], "2": ["11", "", "", "", ""]})
assert a.ipa == "ma35 ma11" and a.pronunciation(True) == "ma24 ma11"
for value in ["3/", "51/34/33", "-", "7", "1.2", "a", "2--4"]:
    try:
        tone_pair(value)
    except ValueError:
        continue
    raise AssertionError(value)

for t, p in [("02", 1 / 6), ("20", 5 / 6), ("405", 0.5), ("3204", 2 / 3), ("2023", 1 / 3)]:
    x = r.synth("a" + t)
    i = round(p * len(x))
    assert np.std(x[i - 64 : i + 64]) < 0.08 * np.std(x), t
    assert np.std(x) > 0.005
    (window,) = creak_windows(t, 5, 17)
    assert np.isclose(window[0], 5 + 12 * p)
    assert window[0] - window[1] >= 5 and window[0] + window[1] <= 17

assert not creak_windows("61", 0, 12)
assert estimate(r.synth("a61"), 0.14) > estimate(r.synth("a55"), 0.14) + 6
assert estimate(r.synth("a61"), 0.8) < estimate(r.synth("a61"), 0.5)
assert estimate(r.synth("a405"), 0.8) > estimate(r.synth("a405"), 0.2) + 8
assert np.array_equal(r.synth("ni22 hɔ53"), r.synth("ni22 hɔ53", sandhi=True))
print("passed")
