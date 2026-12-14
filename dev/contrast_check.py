import argparse
import csv
import json
import sys
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mcpdict import GY, Reader, entries, readings, save

p = argparse.ArgumentParser()
p.add_argument("directory", type=Path)
p.add_argument("out", type=Path)
a = p.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
r = Reader()
meta = json.loads((a.directory / "_詳情.json").read_text("utf8"))
header = a.directory.parent / "data/廣韻.tsv"
if header.exists():
    assert header.open(encoding="utf8").readline().split("\t")[12:26] == GY


def get(name, text):
    tones = json.loads(meta[name]["聲調"])
    return list(readings(name, text, tones))


assert get("北京", "liɑŋ1")[0].ipa == "liɑŋ55"
assert get("廣州", "nɐp7a")[0].ipa == "nɐp5"
assert get("嵊縣", "ŋ̍4-")[0].ipa == "ŋ̍22"
assert get("老國音", "kə")[0].category == "輕聲"
assert get("中唐", "tʂu1/tʂʅu1")[1].ipa == "tʂʅu"
assert get("鄭張上古", "zrɯs/zrɯʔ〚鉏吏{切}〛")[1].ipa == "zrɯʔ"
assert get("中原音韻", "**i4/i4/i4/i4/i4**")[4].category == "4去"
assert get("白－沙上古", "［k］ʰˤret")[0].ipa == "kʰˤret"
assert get("文獻上古", "C.rəŋ")[0].ipa == "rəŋ"
pairs = [
    ("ɿ", "ʅ"),
    ("ʅ", "ʯ"),
    ("ɿ", "ʮ"),
    ("dʰa", "dʱa"),
    ("ŋ̥a", "ŋ̥ʰa"),
    ("ʔej", "ʔ̙ej"),
    ("mʲi", "ˀmʲi"),
    ("ʂʅu", "ʂʅᵊu"),
    ("ẘa", "ẘˤa"),
    ("kæ", "kᵚæ"),
    ("tɕʰin", "tɕʰʷin"),
    ("kroŋ", "kˤroŋ"),
    ("qoŋ", "qoˤŋ"),
    ("ʂen", "ʂeˤn"),
    ("tuŋ", "t̙uŋ"),
    ("toŋ", "t̙oŋ"),
    ("tʰen", "t̙ʰen"),
    ("dɑŋ", "d̙ɑŋ"),
    ("peˤt", "p̙eˤt"),
    ("rnuːb", "rnub"),
]
clips = []
with (a.out / "pairs.tsv").open("w", encoding="utf8") as f:
    w = csv.writer(f, delimiter="\t").writerow
    w(["pair", "A", "B", "duration_A", "duration_B", "relative_distance_if_same_length"])
    for i, (left, right) in enumerate(pairs, 1):
        x, y = map(r.synth, (left, right))
        distance = ""
        if len(x) == len(y):
            distance = float(np.linalg.norm(x - y) / np.linalg.norm(x))
            assert distance > 0.01, (left, right, distance)
        w([i, left, right, len(x) / 16000, len(y) / 16000, distance])
        clips.extend([x, np.zeros(4800), y, np.zeros(12800)])
save(a.out / "pairs.wav", np.concatenate(clips))
clips = []
with (a.out / "history.tsv").open("w", encoding="utf8") as f:
    w = csv.writer(f, delimiter="\t").writerow
    w(["表", "方案", "字", "原拟音", "调类", "合成输入", "开始秒"])
    pos = 0
    for name, char, scheme in [
        ("鄭張上古", "哭", None),
        ("白－沙上古", "㓠", None),
        ("文獻上古", "㒓", None),
        ("廣韻", "東", None),
        ("廣韻", "㐲", "高本漢"),
        ("盛唐", "東", None),
        ("中唐", "㔍", None),
        ("北宋", "㥝", None),
        ("蒙古字韻", "初", None),
        ("中原音韻", "㑳", None),
        ("西儒耳目資", "㑋", None),
        ("老國音", "㩼", None),
    ]:
        raw = next(
            raw
            for c, raw in entries(a.directory / (name + ".tsv"))
            if c == char and (name != "中唐" or "ʯ" in raw)
        )
        for item in get(name, raw):
            if scheme and item.scheme != scheme:
                continue
            x = r.synth(item.ipa)
            w([name, item.scheme, char, item.original, item.category, item.ipa, pos / 16000])
            clips.extend([x, np.zeros(8000)])
            pos += len(x) + 8000
save(a.out / "history.wav", np.concatenate(clips))
for file in ["history.wav", "pairs.wav"]:
    with wave.open(str(a.out / file)) as f:
        print(file, f.getparams())
        assert f.getframerate() == 16000 and f.getnchannels() == 1 and f.getnframes() > 0
