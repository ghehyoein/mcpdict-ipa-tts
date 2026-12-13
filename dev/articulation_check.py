import sys
from pathlib import Path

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


for s in ("iᶽ", "iᶨ", "uᵝ", "uᶹ", "yᶽ", "yᶨ"):
    x, y = reader.synth(s[0]), reader.synth(s)
    assert len(x) == len(y) and len(events(s)) == 1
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
