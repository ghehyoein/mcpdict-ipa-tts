import sys
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.signal import find_peaks

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from render import Reader

reader = Reader()


@lru_cache(None)
def synth(ipa):
    x = reader.synth(ipa)
    assert np.isfinite(x).all() and x.std() > 0.001 and abs(x).max() < 1, ipa
    return x


def periodicity(x):
    x = x - x.mean()
    c = np.correlate(x, x, "full")[len(x) - 1:] / np.arange(len(x), 0, -1)
    return max(c[54:130]) / c[0]


def contacts(x):
    power = np.convolve(x * x, np.hanning(151) / 75, "valid")
    peaks, _ = find_peaks(-10 * np.log10(power + 1e-12), distance=220, prominence=6)
    return (peaks + 75) / 16


for suffix in ("a33", "i24", "u55", "o21", "ɛ35", "a11", "a55"):
    for p in ("v", "ʑ", "ɾ", "z"):
        clear, voiced = (synth(h + p + suffix) for h in ("h", "ɦ"))
        for x in (clear, voiced):
            assert 0.065 < x[:960].std() / x[2080:3360].std() < 0.6, (p, suffix)
        assert periodicity(voiced[:960]) > periodicity(clear[:960]) + 0.17, (p, suffix)
    for p, start in (("ɾ", 960), ("ʈ", 960), ("ts", 1600), ("ɕ", 1600), ("s", 1600)):
        clear, voiced = (synth(p + h + suffix) for h in ("ʰ", "ʱ"))
        assert clear.shape == voiced.shape
        region = slice(start, start + 640)
        assert periodicity(voiced[region]) > periodicity(clear[region]) + 0.07, (p, suffix)
    for p in ("ɾʱ", "ɾʰ", "ɾ̥ʰ", "hɾ", "ɦɾ"):
        i = 960 if p[0] in "hɦ" else 0
        dips = contacts(synth(p + suffix)[i:i + 960])
        assert len(dips) == 1 and 21 < dips[0] < 39, (p, suffix, dips)


for ipa, frames in (
    ("tsʙʯ32", 5), ("sʙʯ55", 3), ("tsʰʙʯ24", 7), ("pʰʙu̜42", 5),
    ("bʙu̜13", 3), ("ɦʙu̜31", 3), ("tθʙʮ435", 5), ("dʙu̜13", 3),
):
    dips = contacts(synth(ipa)[frames * 320 : (frames + 3) * 320])
    assert len(dips) == 2 and 22 < dips[1] - dips[0] < 38, (ipa, dips)


for ipa in ("hβe44", "hvɤʔ5", "ɬa33", "ɸɦe42"):
    x = synth(ipa)
    assert x[:960].std() > 0.065 * x[2080:3360].std(), ipa
for ipa, boundary in (("ɾʱa24", 5), ("hβe44", 6), ("ʈɦɛi34", 6), ("zɦᴀ33", 6),
                      ("d̥z̥ʰʊ24", 9), ("ldy24", 6), ("ɕɸʅ21", 6), ("bʰəʔ21", 5),
                      ("ɲa33", 4), ("ȵa33", 4), ("ɦa13", 4), ("ɬa33", 4)):
    with patch("render.onset_detail"):
        original = reader.synth(ipa)
    x = synth(ipa)
    assert not np.array_equal(x, original), ipa
    assert np.array_equal(x[boundary * 320:], original[boundary * 320:]), ipa
for ipa in ("ɕi55", "iʔ5", "kˤroŋ", "ɾa33", "ni22 hɔ53", "C.raŋ", "hβA", "aɦa"):
    with patch("render.onset_detail"):
        original = reader.synth(ipa)
    assert np.array_equal(synth(ipa), original), ipa
assert np.array_equal(synth("ɾʱa24"), reader.synth("ɾʱa24"))
assert not reader.synth("C.").any()
print("passed", synth.cache_info().currsize)
