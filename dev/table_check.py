import csv
import json
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mcpdict import Reader, entries, readings

root = Path(sys.argv[1])
meta = json.loads((root / "_詳情.json").read_text("utf8"))
r = Reader()


@lru_cache(maxsize=300000)
def supported(segment):
    try:
        r.segments(segment)
        return True
    except ValueError:
        return False


total = Counter()
with open(sys.argv[2], "w", encoding="utf8") as f:
    w = csv.writer(f, delimiter="\t").writerow
    keys = [
        "rows",
        "fields",
        "pitched",
        "no_pitch",
        "silent",
        "segment_error",
        "format_or_tone_error",
    ]
    w(["table", "group", *keys, "segment_examples", "format_examples"])
    for name, info in meta.items():
        if info["地圖集二分區"] == "歷史音":
            continue
        tones = json.loads(info["聲調"])
        counts = Counter()
        missing = {}
        other = {}
        for char, raw in entries(root / (name + ".tsv")):
            counts["rows"] += 1
            try:
                opts = list(readings(name, raw, tones))
            except ValueError:
                counts["fields"] += 1
                counts["format_or_tone_error"] += 1
                if len(other) < 6:
                    other[raw] = 1
                continue
            for item in opts:
                counts["fields"] += 1
                if item.silent:
                    counts["silent"] += 1
                elif not supported(item.segment):
                    counts["segment_error"] += 1
                    if len(missing) < 6:
                        missing[raw] = 1
                else:
                    counts["pitched" if item.contour else "no_pitch"] += 1
        assert counts["fields"] == sum(counts[k] for k in keys[2:])
        total.update(counts)
        total["tables"] += 1
        total["has_pitched"] += int(counts["pitched"] > 0)
        w(
            [
                name,
                info["地圖集二分區"],
                *[counts[k] for k in keys],
                " ".join(missing),
                " ".join(other),
            ]
        )
print(dict(total))
