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


def run(table, ipa, preferred="", tones=None):
    return list(pronunciations(dict(table=table, ipa=ipa, preferred=preferred, tones=json.dumps(tones or {}))))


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
assert run("鄭張上古", "ka/ma", "ma") == ["ma"]
assert run("", "tʰai⁴⁴iaŋ⁰") == ["tʰai44 iaŋ0"]
word = "(tɕʰiəŋ²¹³/tsʰə²¹³tsʰuo⁵⁵)iᴀʔ⁴pʰie²¹³iᴇ⁵²"
first = "tɕʰiəŋ213 iᴀʔ4 pʰie213 iᴇ52"
second = "tsʰə213 tsʰuo55 iᴀʔ4 pʰie213 iᴇ52"
for table in ("", "詞表"):
    assert run(table, word, tones={"4": ["55", "", "", ""]}) == [first, second]
    assert run(table, word, second) == [second]
    assert run(table, "ma³³（ka⁵ / pa⁵）ti²") == ["ma33 ka5 ti2", "ma33 pa5 ti2"]
    assert run(table, "(ka⁵/ma⁵)(ni²/ti²)") == ["ka5 ni2", "ka5 ti2", "ma5 ni2", "ma5 ti2"]
item, = readings("詞表", "ka³⁵/²⁴ma⁵-³", {})
assert item.ipa == "ka35 ma5" and item.pronunciation(True) == "ka24 ma3"
tones = {"1": ["55", "", "", ""], "2": ["42", "", "", ""], "3": ["53", "", "", ""]}
assert run("松桃", "ɕin1 ɕin1 o1 sɿ3", tones=tones) == ["ɕin55 ɕin55 o55 sɿ53"]
assert run("羅田勝利", "Ǿiaŋ2 ti3", tones=tones) == ["iaŋ42 ti53"]
assert run("禹州", "yε2 nai1 nai2", tones=tones) == ["yɛ42 nai55 nai42"]
reader = Reader()
clips = [reader.synth(first), np.zeros(1600, dtype="f4"), reader.synth(second)]
assert np.array_equal(reader.synth(word), np.concatenate(clips))
with zipfile.ZipFile(io.BytesIO(engine(MODULES + DICTIONARY_MODULES))) as archive:
    for name in archive.namelist():
        if name.endswith(".py"):
            compile(archive.read(name), name, "exec")
    assert "dictionary_voice.py" in archive.namelist()
print("Dictionary pronunciation and browser module checks passed")
