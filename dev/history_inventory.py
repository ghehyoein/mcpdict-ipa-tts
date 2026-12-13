import json
import unicodedata
from pathlib import Path


def recipes():
    actions = {}

    def add(key, phone, **kw):
        actions[unicodedata.normalize("NFD", key)] = dict(phone=phone, **kw)

    for key, core, tip in [("ʅ", "ɨ", "ʐ"), ("ʯ", "ʉ", "ʐʷ"), ("ʮ", "ʉ", "zʷ")]:
        add(key, key, blend=[core, tip, 0.72])
    for key, phone in [("ᵊ", "ə"), ("ᵚ", "ɯ"), ("ᶤ", "ɨ"), ("ᶤʷ", "ɨʷ")]:
        add(key, phone, length=0.3)
    for base in "bdɡzȡʐʒʑ":
        add(base + "ʱ", base, breathy=True)
    for base in ["dz", "dʒ", "dʑ"]:
        add(base + "ʱ", base, breathy=True)
    for base in "jɰɥ":
        add("ˀ" + base, base, pre=True)
    for base in ["ŋ̥", "r̥", "ɻ", "ʐ", "ɻʲ", "ʐʲ", "ɻˤ", "ʐˤ", "kʷˤ", "qʷˤ"]:
        add(base + "ʰ", base, asp=True)
    for base in "kq":
        add(base + "ʷʰˤ", base + "ʷˤ", asp=True)
    for base in "wrŋ":
        add(base + "̊ˤ", base + "̥ˤ")
        if base != "ŋ":
            add(base + "̥ˤ", base + "̥ˤ")
    add("ẘ", "w̥")
    add("ɕʰʷ", "ɕʷ", asp=True)
    for base in "mŋʋ":
        add("ˀ" + base + "ʲ", base + "ʲ", pre=True)
    add("ɢʷˤ", "ɢʷˤ")
    add("ŋ̥ʰʷ", "ŋ̥ʷ", asp=True)
    add("ʔ̙", "ʔ̙", offset=["ʔ", "ɦ̙", "ɦ"])
    return actions


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[1] / "models/history.json"
    path.write_text(json.dumps(recipes(), ensure_ascii=False, indent=2) + "\n", encoding="utf8")
