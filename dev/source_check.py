import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clarity import ease_h, modal_mask, periodic_smooth, retraction, source
from kf_ipa_synth.phonetics import SegmentEvent


def event(i, ipa, **kw):
    return SegmentEvent(i * 0.2, (i + 1) * 0.2, ipa, **kw)


special = ["a̰", "a̤", "r", "ɾ", "ɹ", "s", "h", "ɿ", "ʯ", "ʅ", "ʮ"]
for ph in special:
    assert not modal_mask([event(0, ph)], 10).any(), ph
assert not modal_mask([event(0, "a", is_voiced=False)], 10).any()
assert not modal_mask([event(0, "n", is_closure=True)], 10).any()
events = [event(0, "i"), event(1, "h", is_voiced=False), event(2, "ɔ")]
gate = modal_mask(events, 30)
assert np.array_equal(gate, np.repeat([1, 0, 1], 10))
tract = np.zeros((30, 26), dtype="f4")
source(tract, gate)
assert not tract[10:20].any() and not tract[:, :18].any()
assert np.array_equal(np.flatnonzero(tract.any(axis=0)), [18, 19, 20, 22, 24, 25])
assert np.allclose(tract[8, [18, 19, 20, 22, 24, 25]], [0.215, 0.04, 0.10, 0.25, -0.22, -0.22])
assert 0 < tract[9, 22] < tract[8, 22] == tract[21, 22] <= 1
tract.fill(0.95)
source(tract, gate)
assert tract.max() == 1 and (tract[10:20] == 0.95).all()
for mark in ("t̙", "kˤ"):
    marked = [event(0, mark), event(1, "r"), event(2, "a")]
    tract.fill(0)
    retraction(tract, marked, [(0, 30, 20, 0)])
    assert np.array_equal(np.flatnonzero(tract.any(axis=0)), [0, 1, 3, 8, 9])
    assert tract[20, 8] < tract[25, 8] < tract[29, 8] < 0
    assert not tract[:20].any()
    tract.fill(0)
    retraction(tract, marked, [(0, 20, 0, 0), (20, 30, 0, 0)])
    assert not tract.any()
    retraction(tract, [*marked[:2], event(2, "a̘")], [(0, 30, 20, 0)])
    assert not tract.any()
    for vowel in ("aˤ", "a̙", "oˤ"):
        direct = np.zeros_like(tract)
        combined = np.zeros_like(tract)
        retraction(direct, [event(2, vowel)], [(20, 30, 0, 0)])
        retraction(combined, [*marked[:2], event(2, vowel)], [(0, 30, 20, 0)])
        assert direct[25, 8] < direct[20, 8] < 0
        if mark[-1] == vowel[-1]:
            assert np.array_equal(combined, direct)
        else:
            assert combined[20, 8] < direct[20, 8]
        assert (direct[25, 5] > 0) == vowel.startswith("o")
t = np.arange(9600) / 16000
for hz in [60, 176, 500]:
    y = np.sin(2 * np.pi * t * hz) + 0.09 * np.sin(2 * np.pi * t * 3411)
    z = y.copy()
    periodic_smooth(z, np.full(30, hz), gate)
    assert np.array_equal(z[3200:6400], y[3200:6400])
    assert np.isfinite(z).all() and np.max(abs(z - y)) > 0.01
    assert np.array_equal(z[:60], y[:60]) and np.array_equal(z[-60:], y[-60:])
x = np.ones(9600)
ease_h(x, events)
assert x.min() < 0.6 and x[:3200].min() == x[6400:].min() == 1
x[:] = 1
ease_h(x, [events[0], event(1, "h", is_aspiration=True), events[2]])
assert x.min() == 1
print("modal mask, pitch boundaries, protected events and aspiration passed")
