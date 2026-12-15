import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.signal import find_peaks

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mcpdict import Reader, readings
from prosody import schedule

reader = Reader()


def events(s):
    result = []
    schedule(
        reader,
        *reader.segments(s),
        lambda p, n, **kw: result.append((p, n, kw.get("raw_label", ""))),
        lambda n: None,
        False,
    )
    return result


def brightness(x):
    return np.mean(np.diff(x) ** 2) / np.mean(x**2)


def friction_energy(x):
    residuals = []
    for center in range(640, len(x) - 640, 320):
        window = x[center - 400:center + 400].astype(float)
        window -= window.mean()
        corr = np.correlate(window, window, "full")[len(window) - 1:]
        period = 60 + np.argmax(corr[60:135])
        residual = window[period:] - window[:-period]
        residuals.append(np.mean(np.diff(residual) ** 2) / np.mean(window ** 2))
    return np.mean(residuals)


def spectral_flatness(x):
    bands = np.lib.stride_tricks.sliding_window_view(x[320:], 800)[::160]
    power = abs(np.fft.rfft(bands * np.hanning(800))[:, 100:400]) ** 2
    return np.mean(np.exp(np.log(power + 1e-18).mean(axis=1)) / power.mean(axis=1))


def hiss(x):
    power = abs(np.fft.rfft(x * np.hanning(len(x)), 16000)) ** 2
    return power[4400:].sum() / power.sum()


def glottal_pair(ipa):
    with patch("render.ease_glottal_onsets", return_value=[]):
        before = reader.synth(ipa)
    after = reader.synth(ipa)
    assert after.shape == before.shape, ipa
    return before, after


for s in ("ʔa55", "ʔi55", "ʔe53", "ʔˤan", "ʔ̙ej", "ʔoʔ5"):
    before, after = glottal_pair(s)
    assert 0 < after[:640].std() < 0.7 * before[:640].std(), s
    assert after[640:960].std() < 0.8 * before[640:960].std(), s
    assert abs(20 * np.log10(after[1440:2400].std() / before[1440:2400].std())) < 1, s
for s in ("aʔ5", "aʔa", "aʔ i", "ʔ a", "ʔA", "a405", "i55", "ɕi55"):
    assert np.array_equal(*glottal_pair(s)), s
before, after = glottal_pair("ʔsro")
assert after[:640].std() < before[:640].std()
assert np.array_equal(after[640:], before[640:])
before, after = glottal_pair("a ʔa")
start = len(reader.synth("a")) + 1920
assert after[start:start + 320].std() < before[start:start + 320].std()


for s in ("iᶽ", "iᶨ", "uᵝ", "uᶹ", "yᶽ", "yᶨ"):
    y = reader.synth(s)
    with patch("render.use_m33", return_value=False):
        x = reader.synth(s[0])
    assert len(y) == 3840 and len(events(s)) == 1
    assert len(x) == (4800 if s.startswith("i") else 3840)
    assert friction_energy(y) > friction_energy(x) * 1.35, s
    if s.startswith("i"):
        assert hiss(y) > 4 * hiss(x), s
        assert spectral_flatness(y) > 4 * spectral_flatness(reader.synth("i")), s
    else:
        assert brightness(y) > brightness(x) * 1.35, s
    assert np.array_equal(y, reader.synth(s))
    assert len(reader.synth(s + "ː")) == 2 * len(y)

for weak, full in (("aⁿ", "an"), ("aᵐ", "am"), ("aᵑ", "aŋ"), ("liⁿ", "lin")):
    assert events(weak)[-1] == (full[-1], 2, "tail")
    assert events(full)[-1][1] == 5
    x, y = reader.synth(weak), reader.synth(full)
    assert len(y) - len(x) == 960
    assert np.sum(x[-640:] ** 2) < np.sum(y[-1600:] ** 2) * 0.5
assert events("ᵑɡak")[0] == ("ŋ", 2, "lead")
assert events("lⁿə")[0][2] == "̃"
assert events("ᵐba")[0][2] == "lead"
assert len(events("ã")) == 1
for s in ("v̩", "ʋ̩", "β̩", "ɭ̩", "ʒ̍ʷ", "ɹ̩", "ʑ̩"):
    assert len(reader.synth(s)) >= 3200
    assert events(s)[0][2].startswith("syllable")
for s in ("ʀa", "aʀ", "tjaʀ"):
    x = reader.synth(s)
    a = 0
    for p, n, _ in events(s):
        if p == "ʀ":
            break
        a += n
    y = x[a * 320 : (a + n) * 320]
    db = 10 * np.log10(1e-10 + np.convolve(y * y, np.hanning(193) / 96, "same"))
    peaks, _ = find_peaks(-db, distance=320, prominence=6)
    assert len(peaks) == (3 if s == "ʀa" else 2), (s, peaks)
    assert np.all((np.diff(peaks) > 480) & (np.diff(peaks) < 800))
for s in ["ǀ55", "ǂʷ5", "ǁ", "ǃ", "ʘ"]:
    x = reader.synth(s)
    assert x.std() > 0.014 and 0.12 < np.max(abs(x)) < 0.95
for l, r in [
    ("ɓa", "ba"),
    ("ɗa", "da"),
    ("χa", "xa"),
    ("ʁa", "ɣa"),
    ("ɢa", "ɡa"),
    ("ma", "m̥a"),
    ("ba", "bʱa"),
    ("ka", "qa"),
    ("ᴇ", "ᴇ̃"),
    ("nˡɔ", "nɔ"),
    ("kˤroŋ", "kˤoŋ"),
    ("ʔsro", "sro"),
    ("kʷˤra", "kˤra"),
    ("v̩", "ʋ̩"),
]:
    x, y = reader.synth(l), reader.synth(r)
    assert len(x) != len(y) or np.linalg.norm(x - y) > 0.02 * np.linalg.norm(y), (l, r)
assert [p for p, n, k in events("tθʰaŋ")] == list("tθhaŋ")
assert np.array_equal(reader.synth("Cᵐ.a"), reader.synth("a"))
tones = {"1": ["55", "1", "1a", "陰平", ""], "2": ["13/3", "2", "2", "入", ""]}
assert [o.ipa for o in readings("遼陽", "tsa1/tʂa1", tones)] == ["tsa55", "tʂa55"]
item = next(readings("焦作", "pa2", tones))
assert item.ipa == "pa13" and item.pronunciation(True) == "pa3"
assert next(readings("1792宜興", "a1〚注〛", tones)).ipa == "a55"
assert not reader.synth("C.").any()
for s in ("ᶽ", "ᵐ", "ɿ~ʅ", "iᶽːː", "?"):
    try:
        reader.synth(s)
    except ValueError:
        continue
    raise AssertionError(s)
print("passed")
