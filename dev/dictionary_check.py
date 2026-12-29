import io
import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from build_html import engine, MODULES, DICTIONARY_MODULES
from dictionary_voice import pronunciations
from mcpdict import readings
from render import Reader
import numpy as np


def run(table, ipa, preferred="", tones=None, **options):
    return list(pronunciations(dict(table=table, ipa=ipa, preferred=preferred, tones=json.dumps(tones or {}), **options)))


for raw, expected in (
    ("［ɢ［（r）ə［r］", "ɢər"),
    ("［ʔ］ʷˤi［ŋ］", "ʔʷˤiŋ"),
    ("ni［ŋ］", "niŋ"),
    ("ni[ŋ]", "niŋ"),
    ("［k］uʔ", "kuʔ"),
    ("ʔi［t］", "ʔit"),
    ("［k］r［ə］m", "krəm"),
    ("k（r）［ə］m", "kəm"),
    ("l̥ˤi［n］ (W dialect)", "l̥ˤin"),
):
    assert run("白－沙上古", raw) == [expected]
assert run("白－沙上古", "s－［q］ʷi［n|ŋ］－s") == ["sqʷins", "sqʷiŋs"]
assert run("鄭張上古", "ni［ŋ］") == ["ni"]
assert run("白－沙上古", "C.raŋ/kˤroŋ") == ["raŋ", "kˤroŋ"]
assert run("文獻上古", "kroŋ/kaŋ") == ["kroŋ", "kaŋ"]
assert run("鄭張上古", "ka/ma", "ma") == ["ma"]
dong = "toung/tuwng/tung/tung/tuŋ/tuŋ/toŋ/tuŋ/tuŋ/təwŋ/tuŋ/tuŋ/tuŋ/tuŋ/t̙uŋ/tuŋ/tuŋ/to̯uɴ/端一東平/通攝/通合一平東端/上平聲1東/上平1東/德紅切"
assert run("廣韻", dong, "tuŋ") == ["tuŋ"] * 10
assert run("廣韻", dong, "tuŋ", oncePerReading=False) == ["tuŋ"] * 10
assert run("廣韻", dong, "tuŋ", oncePerReading=True) == ["tuŋ"]
assert run("廣韻", dong, "t̙uŋ", oncePerReading=True) == ["t̙uŋ"]
assert run("廣韻", dong, oncePerReading=True) == run("廣韻", dong)
assert run("廣韻", dong + "、" + dong, "tuŋ", oncePerReading=True) == ["tuŋ", "tuŋ"]
assert run("", "tʰai⁴⁴iaŋ⁰") == ["tʰai44 iaŋ0"]
word = "(tɕʰiəŋ²¹³/tsʰə²¹³tsʰuo⁵⁵)iᴀʔ⁴pʰie²¹³iᴇ⁵²"
first = "tɕʰiəŋ213 iᴀʔ4 pʰie213 iᴇ52"
second = "tsʰə213 tsʰuo55 iᴀʔ4 pʰie213 iᴇ52"
for table in ("", "詞表"):
    assert run(table, word, tones={"4": ["55", "", "", ""]}) == [first, second]
    assert run(table, word, second) == [second]
    assert run(table, "ka/pa ／ ta") == ["ka", "pa", "ta"]
    assert run(table, "ka/ka") == ["ka", "ka"]
    assert run(table, "ka/ka", "ka", oncePerReading=False) == run(table, "ka/ka", "ka")
    assert run(table, "ka/ka", "ka", oncePerReading=True) == ["ka"]
    assert run(table, "(ka/pa)ma") == ["ka ma", "pa ma"]
    assert run(table, "ka³⁵/²⁴ / pa⁵⁵") == (["ka35", "pa55"] if table else ["ka35/24", "pa55"])
    assert run(table, "ma³³（ka⁵ / pa⁵）ti²") == ["ma33 ka5 ti2", "ma33 pa5 ti2"]
    assert run(table, "(ka⁵/ma⁵)(ni²/ti²)") == ["ka5 ni2", "ka5 ti2", "ma5 ni2", "ma5 ti2"]
item, = readings("詞表", "ka³⁵/²⁴ma⁵-³", {})
assert item.ipa == "ka35 ma5" and item.pronunciation(True) == "ka24 ma3"
tones = {"1": ["55", "", "", ""], "2": ["42", "", "", ""], "3": ["53", "", "", ""]}
assert run("松桃", "ɕin1 ɕin1 o1 sɿ3", tones=tones) == ["ɕin55 ɕin55 o55 sɿ53"]
assert run("羅田勝利", "Ǿiaŋ2 ti3", tones=tones) == ["iaŋ42 ti53"]
assert run("禹州", "yε2 nai1 nai2", tones=tones) == ["yɛ42 nai55 nai42"]
zy = "tuŋ1/tuŋ1/twoŋ1/tuŋ1/tuŋ1"
assert run("中原音韻", zy, "tuŋ1", tones, oncePerReading=True) == ["tuŋ55"]
assert run("中原音韻", zy, "twoŋ1", tones, oncePerReading=True) == ["twoŋ55"]
reader = Reader()
assert run("中唐", "ka1/pa2", tones=tones) == ["ka55", "pa42"]
assert run("中唐", "ka1/pa2", "pa2", tones=tones) == ["pa42"]
gap = np.zeros(1920, dtype="f4")
clips = [reader.synth(first), gap, reader.synth(second)]
expected = np.concatenate([reader.synth("ka"), gap, reader.synth("pa")])
for text in ("ka pa", "ka/pa", "ka ／ pa", "/ka/ /pa/"):
    assert np.array_equal(reader.synth(text), expected)
assert np.array_equal(reader.synth("ka³⁵/²⁴/pa⁵⁵", sandhi=True), reader.synth("ka24 pa55"))
assert np.array_equal(reader.synth(word), np.concatenate(clips))
with zipfile.ZipFile(io.BytesIO(engine(MODULES + DICTIONARY_MODULES))) as archive:
    for name in archive.namelist():
        if name.endswith(".py"):
            compile(archive.read(name), name, "exec")
    assert "dictionary_voice.py" in archive.namelist()
    assert len([name for name in archive.namelist() if name.startswith("models/m33/")]) == 247
    for ipa in ("i", "i1", "i4", "i5", "i6", "i35", "i53", "i61", "i213"):
        samples = np.frombuffer(archive.read("models/m33/" + ipa), dtype="<i2") / 32767
        np.testing.assert_allclose(samples, reader.synth(ipa), atol=2e-5)
print("Dictionary pronunciation and browser module checks passed")
