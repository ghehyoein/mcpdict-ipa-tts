import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clarity import ease_h, modal_mask, periodic_smooth, source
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
assert np.any(tract[:10])
light = np.zeros_like(tract)
source(light, gate, light=True)
assert np.array_equal(light[10:20], tract[10:20])
assert np.array_equal(np.flatnonzero((light != tract).any(axis=0)), [18, 20, 22])
assert 0 < light[9, 22] < light[8, 22] == light[21, 22] <= 1
light.fill(0.95)
source(light, gate, light=True)
assert light.max() == 1 and (light[10:20] == 0.95).all()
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
