import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from certain import project
from mcpdict import OLD, Reader, entries, readings

r = Reader()
cases = {
    "C.raŋ": "raŋ",
    "C．mˤok": "mˤok",
    "C．nik": "nik",
    "［ŋ］ʷat": "ŋʷat",
    "ni［ŋ］": "niŋ",
    "ni[ŋ]": "niŋ",
    "［k］uʔ": "kuʔ",
    "ʔi［t］": "ʔit",
    "［k］ʰˤret": "kʰˤret",
    "[kʰ]ˤok": "kʰˤok",
    "nˤə（ŋ）ʔ": "nˤəʔ",
    "t(r)a": "ta",
    "［r］aŋ－s": "raŋs",
    "N－kʷˤaŋ": "kʷˤaŋ",
    "Cə．ləŋ": "ələŋ",
    "（［m］ə．）ruʔ": "ruʔ",
    "[a]ca": "aca",
    "Cə．ts［a］mʔ": "ətsamʔ",
    "[a]ʔ": "aʔ",
    "［k］r［ə］m": "krəm",
    "［sə－l］［ə］m": "sələm",
    "kr［ə］m": "krəm",
    "［m］ˤ［ə］［n］": "mˤən",
    "［l］［u］": "lu",
}
for raw, expected in cases.items():
    (item,) = readings("白－沙上古", raw, {})
    assert item.original == raw and item.ipa == expected, (raw, item)
    assert np.array_equal(r.synth(raw), r.synth(expected)), raw
assert project("ni［ŋ］")[0] == "ni"
assert project("ni［ŋ］ (W dialect)", bs=True)[0] == "niŋ"
raw = "s－［q］ʷi［n|ŋ］－s"
items = list(readings("白－沙上古", raw, {}))
assert [i.ipa for i in items] == ["sqʷins", "sqʷiŋs"]
assert all(i.original == raw for i in items)
assert np.array_equal(r.synth(raw), r.synth("sqʷins sqʷiŋs"))
assert r.segments("ca")[0][0] == "c"
assert not np.array_equal(r.synth("ca"), r.synth("Ca"))
for raw in ("C.", "［k］", "t（ə）m", "A", "C. A"):
    audio = r.synth(raw)
    assert len(audio) == 3840 and not audio.any(), raw
    if " " not in raw:
        (item,) = readings("白－沙上古", raw, {})
        assert item.silent and not item.audio(r, "35").any(), raw
assert np.array_equal(r.synth("C. A raŋ"), r.synth("A raŋ"))
assert len(r.synth("ni22 A hɔ53")) == len(r.synth("ni22 hɔ53")) + 3840
for raw in ["［kʰ", "n[ə）n", "spʰrins?"]:
    try:
        r.synth(raw)
    except ValueError:
        pass
    else:
        raise AssertionError(raw)
assert np.array_equal(r.synth("ka/pa"), r.synth("ka pa"))
assert project("k〈r〉oŋ", bs=True)[0] == "kroŋ"
if len(sys.argv) == 1:
    print("Placeholder and uncertainty checks passed")
    sys.exit(0)
counts = {}
for name in sorted(OLD):
    partial = refused = ok = 0
    for char, raw in entries(Path(sys.argv[1]) / (name + ".tsv")):
        for o in readings(name, raw, {}):
            if o.silent:
                assert not o.audio(r).any()
                continue
            try:
                r.segments(o.ipa)
            except ValueError:
                refused += 1
                continue
            assert not re.search(r"[B-Z．.－?（）［］()\[\]]", o.ipa)
            if "略去" in o.note or "A 留空" in o.note:
                partial += 1
            ok += 1
    counts[name] = {"playable": ok, "partial": partial, "refused": refused}
print(json.dumps(counts, ensure_ascii=False))
