import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mcpdict import Reader, entries, readings

root = Path(sys.argv[1])
meta = json.loads((root / "_詳情.json").read_text("utf8"))
reader = Reader()
failed = []
tested = 0
with open(sys.argv[2], encoding="utf8") as inp, open(sys.argv[3], "w", encoding="utf8") as out:
    write = csv.writer(out, delimiter="\t").writerow
    write(["table", "char", "source", "input", "samples", "rms"])
    for row in csv.DictReader(inp, delimiter="\t"):
        if int(row["pitched"]) == 0:
            continue
        name = row["table"]
        tones = json.loads(meta[name]["聲調"])
        for char, raw in entries(root / (name + ".tsv")):
            try:
                options = list(readings(name, raw, tones))
                for item in options:
                    if not item.contour:
                        continue
                    try:
                        reader.segments(item.segment)
                    except ValueError:
                        continue
                    break
                else:
                    continue
            except ValueError:
                continue
            try:
                x = reader.synth(item.ipa)
                write([name, char, raw, item.ipa, len(x), float(np.sqrt(np.mean(x * x)))])
            except (ValueError, RuntimeError, KeyError) as e:
                failed.append([name, char, raw, str(e)])
            tested += 1
            break
        else:
            raise AssertionError(name)
print("tested", tested, "failures", failed)
assert not failed
