import io
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from build_html import engine, MODULES, DICTIONARY_MODULES
from dictionary_voice import pronunciations


def run(table, ipa, preferred=""):
    return list(pronunciations(dict(table=table, ipa=ipa, preferred=preferred, tones="{}")))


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
with zipfile.ZipFile(io.BytesIO(engine(MODULES + DICTIONARY_MODULES))) as archive:
    for name in archive.namelist():
        if name.endswith(".py"):
            compile(archive.read(name), name, "exec")
    assert "dictionary_voice.py" in archive.namelist()
print("Dictionary pronunciation and browser module checks passed")
