import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from approximation import approximate
from mcpdict import Reader, readings

r = Reader()
tones = {
    str(i): [v, "", "", "", ""]
    for i, v in enumerate(["55", "35", "33", "11", "23", "22", "55", "33", "22"], 1)
}
for name, raw, expected in [
    ("鄭張上古", "l'ɯːɡs", "lɯːɡs"),
    ("鄭張上古", "ʔr'eːw", "ʔreːw"),
    ("鄭張上古", "kleːŋʔ'", "kleːŋʔ"),
    ("鄭張上古", "skʷe1", "skʷe"),
    ("如東", "pǫ1", "po55"),
    ("原石臺", "kǫ̃1", "kõ55"),
    ("南充龍蟠", "tşʰan2", "tʂʰan35"),
    ("五臺", "tsuɤ̃ɯ᷈1", "tsuɤ̃ɯ55"),
    ("陽朔葡萄", "ḷi1", "li55"),
    ("陽朔葡萄", "ṃəi6", "məi22"),
    ("陽朔葡萄", "ṇəŋ6", "nəŋ22"),
    ("安仁", "ṇ3", "n̩33"),
    ("貴縣", "łɐŋ5", "ɬɐŋ23"),
    ("榆社", "tuɛı5", "tuɛi23"),
    ("越南南圻", "cᴧt7", "cʌt55"),
    ("土默特左旗", "ηɔ5", "ŋɔ23"),
    ("定襄", "ȥəŋ2", "ʐəŋ35"),
    ("香港", "dung1", "tʊŋ55"),
    ("香港", "hok6", "hɔk22"),
    ("香港", "sap6-sing1", "sɐp22 sɪŋ55"),
]:
    (item,) = readings(name, raw, tones)
    assert item.ipa == expected, (name, raw, item)
    x = item.audio(r)
    assert np.array_equal(x, r.synth(expected)) and x.std() > 0.001
assert approximate("其他", "ṇa") == "ṇa"
assert approximate("鄭張上古", "kʰluːm'") == "kʰluːm"
for a, b in [
    ("C.raŋ", "raŋ"),
    ("C．ŋˤaʔ", "ŋˤaʔ"),
    ("kǫ̃", "kõ"),
    ("l'iːŋ", "liːŋ"),
    ("tşan", "tʂan"),
    ("ɯ᷈", "ɯ"),
    ("ḷi", "li"),
    ("l∅", "lø"),
]:
    assert np.array_equal(r.synth(a), r.synth(b)), a
for raw, expected, ms in [
    ("dAk", "dAk", 60),
    ("tʰAk", "tʰAk", 100),
    ("lAjʔ", "lAjʔ", 80),
    ("ɢrAk", "ɢrAk", 200),
    ("Cə．lAk", "lAk", 80),
    ("sə－lAk－s", "slAks", 120),
]:
    (item,) = readings("白－沙上古", raw, {})
    assert item.segment == expected and not item.silent
    x = item.audio(r)
    assert np.array_equal(x, r.synth(raw))
    start = ms * 16
    assert x[:start].any() and x[start + 3840 :].any(), raw
    assert not x[start : start + 3840].any(), raw
for raw in ("［t．qʰ］（r）A", "［ɢ］（r）A"):
    (item,) = readings("白－沙上古", raw, {})
    assert item.segment.endswith("A") and not item.silent
    assert np.array_equal(r.synth(raw), item.audio(r))
for raw in ("A", "C."):
    (item,) = readings("白－沙上古", raw, {})
    assert item.silent and not item.segment
    assert not np.any(r.synth(raw)) and not item.audio(r).any()
a, b = readings("羅定泗綸", "ʂit7?/ȵit7", tones)
assert a.ipa == "ʂit55" and b.ipa == "ȵit55" and a.scheme != b.scheme
assert [i.ipa for i in readings("鶴山沙坪", "tut,yt7", tones)] == ["tut55", "yt55"]
assert r.segments("c")[0] == ["c"]
assert not np.array_equal(r.synth("ca"), r.synth("Ca"))
assert np.array_equal(r.synth("A/ka"), np.concatenate([r.synth("A"), r.synth("ka")]))
for s in ("a?", "[ʔ", "a~i", "x❌a"):
    try:
        r.synth(s)
    except ValueError:
        continue
    raise AssertionError(s)
for name, raw, expected in [
    ("國語", "q", "tɕʰ"),
    ("鄭張上古", "spʰrins?", "spʰrins"),
    ("高雄", "hngh", "hŋ̍ʔ"),
    ("揚州", "suəʔ7(?)", "suəʔ55"),
    ("臨湘詹橋", "mo?7", "mo55"),
    ("象山爵溪", "pʰ53变调襻纽~ᴇ5", "pʰ53 ᴇ5"),
]:
    (item,) = readings(name, raw, tones)
    assert item.original == raw and item.ipa == expected and item.audio(r).any()
for name, raw in [
    ("榮成崖頭", "l"),
    ("固原", "ʐl"),
    ("固原", "r"),
    ("陽新木港", "z"),
    ("化州", "ʔ"),
    ("劍閣江口", "tʂʰ"),
    ("寧城八里罕", "tɕ̃"),
    ("1884新甯", "tl"),
    ("禹州", "d"),
]:
    (item,) = readings(name, raw, tones)
    assert item.ipa == raw and np.array_equal(item.audio(r), r.synth(raw))
for name, raw in [("白－沙上古", "［ɢ［（r）ə［t］"), ("禹州", ","), ("大安", "̃"), ("青島", "?")]:
    (item,) = readings(name, raw, tones)
    assert item.silent and not item.audio(r).any()
kinds = list(readings("東莞東坑", "t/tsai/i1", tones))
assert [x.ipa for x in kinds] == ["tai55", "tsi55"] and kinds[0].scheme != kinds[1].scheme
assert np.array_equal(r.synth("kr［ə］m"), r.synth("krəm"))
print("passed")
