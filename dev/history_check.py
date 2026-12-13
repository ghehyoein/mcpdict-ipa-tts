import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from mcpdict import Reader, entries, readings

p = argparse.ArgumentParser()
p.add_argument("directory", type=Path)
p.add_argument("out", type=Path)
p.add_argument("--samples", type=int, default=12)
args = p.parse_args()
args.out.mkdir(exist_ok=True, parents=True)
meta = json.loads((args.directory / "_詳情.json").read_text("utf8"))
r = Reader()


@lru_cache(None)
def check(s):
    try:
        phones, _ = r.segments(s)
        return True, tuple(ph for ph in phones if ph in r.history)
    except ValueError as e:
        return False, str(e)


stats = {}
buckets = defaultdict(dict)
novel = {}
with (args.out / "unresolved.tsv").open("w", encoding="utf8") as f:
    write = csv.writer(f, delimiter="\t").writerow
    write(["字表", "字", "原始字段", "方案", "待释读", "原因"])
    for name, info in meta.items():
        if info.get("地圖集二分區") != "歷史音":
            continue
        tones = json.loads(info["聲調"])
        counts = Counter()
        for char, raw in entries(args.directory / (name + ".tsv")):
            counts["rows"] += 1
            try:
                opts = list(readings(name, raw, tones))
            except ValueError as e:
                write([name, char, raw, "", "", str(e)])
                counts["schema_error_rows"] += 1
                continue
            for item in opts:
                counts["fields"] += 1
                ok, result = check(item.segment)
                if item.silent:
                    counts["silent"] += 1
                    assert not item.audio(r).any()
                    continue
                if not item.segment:
                    result = item.note
                if ok and ("略去" in item.note or "A 留空" in item.note):
                    counts["partial"] += 1
                if not ok:
                    counts["unresolved"] += 1
                    write([name, char, raw, item.scheme, item.original, result])
                    continue
                counts["parsed"] += 1
                counts["with_pitch" if item.contour else "segments_only"] += 1
                row = (name, item.scheme, char, item.original, item.category, item.ipa)
                buckets[name, item.scheme].setdefault(item.ipa, row)
                for key in result:
                    novel.setdefault(key, row)
        print(name, dict(counts), flush=True)
        stats[name] = dict(counts)
rng = random.Random(20261213)
picks = list(novel.values())
for group in buckets.values():
    picks.extend(rng.sample(list(group.values()), min(args.samples, len(group))))
picks = list(dict.fromkeys(picks))
fails = []
with (args.out / "synthesis.tsv").open("w", encoding="utf8") as f:
    write = csv.writer(f, delimiter="\t").writerow
    write(["字表", "方案", "字", "原拟音", "调类", "合成输入", "采样点数", "RMS", "峰值"])
    for row in picks:
        try:
            x = r.synth(row[-1])
            write([*row, len(x), float(np.sqrt(np.mean(x * x))), float(abs(x).max())])
        except (ValueError, RuntimeError, KeyError) as e:
            fails.append([row, str(e)])
for key in r.history:
    try:
        r.synth(key + "a")
    except (ValueError, RuntimeError, KeyError) as e:
        fails.append([key, str(e)])
summary = {
    "tables": stats,
    "totals": dict(sum(map(Counter, stats.values()), Counter())),
    "groups": len(buckets),
    "distinct_inputs": len(set().union(*buckets.values())),
    "tested_records": len(picks),
    "tested_inputs": len({x[-1] for x in picks}),
    "actions": len(r.history),
    "actions_in_text": len(novel),
    "failures": fails,
}
print({k: v for k, v in summary.items() if k != "tables"})
(args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), "utf8")
assert not fails and all(not s.get("schema_error_rows") for s in stats.values())
