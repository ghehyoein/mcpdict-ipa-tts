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
    "［ŋ］ʷat": "at",
    "ni［ŋ］": "ni",
    "［k］ʰˤret": "ret",
    "[kʰ]ˤok": "ok",
    "nˤə（ŋ）ʔ": "nˤəʔ",
    "t(r)a": "ta",
    "［r］aŋ－s": "aŋs",
    "N－kʷˤaŋ": "kʷˤaŋ",
    "Cə．ləŋ": "ələŋ",
    "（［m］ə．）ruʔ": "ruʔ",
    "[a]ca": "ca",
    "s－［q］ʷi［n|ŋ］－s": "sis",
}
for raw, expected in cases.items():
    (item,) = readings("白－沙上古", raw, {})
    assert item.original == raw and item.ipa == expected and "略去" in item.note, (raw, item)
    assert np.array_equal(r.synth(raw), r.synth(expected)), raw
assert r.segments("ca")[0][0] == "c"
assert not np.array_equal(r.synth("ca"), r.synth("Ca"))
for raw in [
    "C.",
    "［k］",
    "dAk",
    "［kʰ",
    "t（ə）m",
    "Cə．ts［a］mʔ",
    "n[ə）n",
    "ka/pa",
    "spʰrins?",
    "[a]ʔ",
    "A",
]:
    try:
        r.synth(raw)
    except ValueError:
        pass
    else:
        raise AssertionError(raw)
assert project("k〈r〉oŋ", bs=True)[0] == "kroŋ"
if len(sys.argv) == 1:
    print("Placeholder and uncertainty checks passed")
    sys.exit(0)
counts = {}
for name in sorted(OLD):
    partial = refused = ok = 0
    for char, raw in entries(Path(sys.argv[1]) / (name + ".tsv")):
        for o in readings(name, raw, {}):
            try:
                r.segments(o.ipa)
            except ValueError:
                refused += 1
                continue
            assert not re.search(r"[A-Z．.－?（）［］()\[\]]", o.ipa)
            if "略去" in o.note:
                partial += 1
            ok += 1
    counts[name] = {"playable": ok, "partial": partial, "refused": refused}
print(json.dumps(counts, ensure_ascii=False))
