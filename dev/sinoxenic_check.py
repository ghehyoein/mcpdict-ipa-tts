import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mcpdict import Reader, entries, readings
from sinoxenic import EAST

r = Reader()
tones = {
    str(i): [v, "", "", "", ""]
    for i, v in enumerate(("33", "21", "313", "35", "35", "21", "35", "21"), 1)
}

for name, raw, expected in [
    ("越南", "giang", ["zaːŋ33"]),
    ("越南", "nhaats", ["ɲət35"]),
    ("越南", "thuyr", ["tʰui313"]),
    ("越南", "hocj", ["hɔkp21"]),
    ("朝鮮", "gang", ["kaŋ"]),
    ("朝鮮", "ryang(yang)", ["ɾjaŋ", "jaŋ"]),
    ("朝鮮", "ssang", ["s͈aŋ"]),
    ("朝鮮", "kkik", ["k͈ik"]),
    ("中世朝鮮", "ir", ["ir"]),
    ("日語吳音", "**iti**", ["itɕi"]),
    ("日語漢音", "**kou(kau)**", ["kou"]),
    ("日語近世唐音", "roʰaɴ", ["roʰaɴ"]),
    ("日語近世唐音", "ʰɯ", ["ʰɯ"]),
    ("日語未歸類字音", "`ma`", ["ma"]),
    ("日語慣用音", "**zyuu(dyuu)**", ["ʑuu"]),
    ("日語唐音", "tyen", ["tɕen"]),
    ("安岳大平", "n~la1", ["na33", "la33"]),
    ("寧遠中和", "z~dʒɿ3", ["zɿ313", "dʒɿ313"]),
    ("上栗", "lien~ŋ2", ["lien21", "lieŋ21"]),
    ("余慶", "nuæ̃>nuæ5", ["nuæ̃35", "nuæ35"]),
    ("安仁", "ṇ3", ["n̩313"]),
    ("北京", "ma", ["ma"]),
    ("蘇州東村", "mi2/4/6", ["mi21", "mi35", "mi21"]),
    ("嘉義", "tai1*", ["tai33"]),
    ("永定", "sei1@", ["sei33"]),
    ("平定", "liəʔ7/", ["liəʔ35"]),
    ("蘇州東村", "tsɿ1/3", ["tsɿ33", "tsɿ313"]),
    ("白－沙上古", "［ŋ］ew  (< uvular?)", ["ŋew"]),
]:
    opts = list(readings(name, raw, tones))
    assert [o.ipa for o in opts] == expected, (name, raw, opts)
    assert len({o.scheme for o in opts}) == len(opts)
    for o in opts:
        x = r.synth(o.ipa)
        assert np.isfinite(x).all() and x.std() > 0.001
(uncertain,) = readings("北京", "ma1?", tones)
assert uncertain.ipa == "ma33" and uncertain.audio(r).any()
for name, raw in [
    ("越南", "hoc"),
    ("越南", "giang?"),
    ("朝鮮", "gang()"),
    ("中世朝鮮", "C.ir"),
    ("日語唐音", "**aka"),
    ("日語吳音", "x"),
    ("日語漢音", "kou(kau)?"),
    ("日語近世唐音", "?"),
]:
    try:
        list(readings(name, raw, tones))
    except ValueError:
        continue
    raise AssertionError((name, raw))
for a, b in [("s͈i", "si"), ("k͈ik", "kik"), ("ʰɯ", "ɯ"), ("roʰaɴ", "roaɴ")]:
    x, y = r.synth(a), r.synth(b)
    assert x.shape != y.shape or np.linalg.norm(x - y) > 0.02 * np.linalg.norm(y)
if len(sys.argv) > 1:
    base = Path(sys.argv[1])
    meta = json.loads((base / "_詳情.json").read_text("utf8"))
    seen = set()
    for name in sorted(EAST):
        rows = count = 0
        for char, raw in entries(base / (name + ".tsv")):
            rows += 1
            options = list(readings(name, raw, json.loads(meta[name]["聲調"])))
            assert options
            for item in options:
                count += 1
                r.segments(item.segment)
                if item.ipa not in seen:
                    x = r.synth(item.ipa)
                    assert np.isfinite(x).all() and x.std() > 0.001, (name, char, raw)
                    seen.add(item.ipa)
        print(name, rows, count)
    print(len(seen))
print("passed")
