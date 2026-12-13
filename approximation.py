import re
import unicodedata

DONGKENG = {
    "h/jau/ɔ1": ("hau1", "jɔ1"),
    "tsʰ/tsu5/tsʰ/tsu6": ("tsʰu5", "tsu6"),
    "pʰ/fɐu/u5/pʰ/fɐu/u6": ("pʰɐu5", "fu6"),
    "ts/tsʰək8": ("tsək8", "tsʰək8"),
    "t/tsai/i1": ("tai1", "tsi1"),
    "t/niu3/t/niu5": ("tiu3", "niu5"),
}

REPLACEMENTS = {
    "ǫ": "o",
    "ş": "ʂ",
    "ı": "i",
    "ᴧ": "ʌ",
    "ł": "ɬ",
    "η": "ŋ",
    "ȥ": "ʐ",
    "ƞ": "n̩",
    "ө": "ø",
    "ƈ": "c",
    "ȷ": "j",
}
LOCAL = {
    "亹源": {"l∅": "lø"},
    "安定馬家砭": {"v∅": "vø"},
    "蕭山南陽": {"m̱": "m̩"},
    "陽新洋港": {"m~": "m̩"},
    "松桃": {"t.ɕiu": "tɕiu"},
    "古晉河婆話": {"ŋ`": "ŋ̍"},
    "宜豐": {"tȷi": "tɕi"},
    "太原呼延": {"zμ": "zu"},
    "太原上蘭": {"zμ": "zu"},
    "太原王封": {"zμ": "zu"},
    "榆次鳴謙": {"zμ": "zu"},
}
DIALECTS = {
    "ǫ": {"原石臺", "如東豐利", "如東豐西", "如東", "如皋白蒲"},
    "ş": {"南充龍蟠", "長安韋曲"},
    "ı": {"榆社", "安仁禾市"},
    "ᴧ": {"越南南圻"},
    "ł": {"貴縣", "賓陽甘棠", "賓陽思隴", "賓陽陳平"},
    "η": {"土默特左旗", "中山坦洲", "1604馬尼拉漳州"},
    "ȥ": {"定襄", "綏德"},
    "ƞ": {"新洲", "沅江草尾"},
    "ө": {"婺源中雲", "德興新營"},
    "ƈ": {"臨武曉言塘"},
}
MARKS = {
    "五臺": ("ɯ᷈", "ɯ"),
    "金堂竹篙": ("p̈", "p"),
    "萊西前張管寨": ("ǎ", "a"),
    "婺源溪頭": ("ǣ", "æ"),
    "興國": ("ī", "i"),
    "興國茶園": ("ā", "a"),
}
PREFIX = {"元江", "陽新國和", "冷水江錫礦山", "隆回", "汝城延壽", "古晉河婆話", "嘉禾塘村"}
TONE_MARKS = {"合水", "合水段家集", "泗縣", "太平洪田", "太平民主"}
TABLES = (
    set(LOCAL)
    | set(MARKS)
    | PREFIX
    | TONE_MARKS
    | set().union(*DIALECTS.values())
    | {"陽朔葡萄", "吉水金灘", "潞城", "禹州"}
)


def approximate(name, s):
    if name == "鄭張上古":
        if s == "skʷe1":
            return "skʷe"
        return re.sub(r"(?<=[lr])'|(?<=[ɯʔm])'$", "", s)
    if name not in TABLES:
        return s
    s = LOCAL.get(name, {}).get(s, s)
    for key, tables in DIALECTS.items():
        if name in tables:
            s = s.replace(key, REPLACEMENTS[key])
    if name == "陽朔葡萄":
        s = re.sub("([lmn])̣", r"\1", unicodedata.normalize("NFD", s))
    if name in MARKS:
        a, b = MARKS[name]
        s = s.replace(a, b)
    if name in PREFIX:
        s = s.lstrip("̃̊")
    if name in TONE_MARKS:
        s = s.rstrip("꜀꜄⁻")
    if name in {"潞城", "吉水金灘", "禹州"}:
        s = s.strip("~")
    return s


DIRECT = {k: v for table in LOCAL.values() for k, v in table.items()}
DIRECT.update({"~ɣæ̃": "ɣæ̃", "~ɕyɔn": "ɕyɔn", "tʰiaŋ~": "tʰiaŋ"})


def bare_ipa(s):
    if not s:
        return s
    s = DIRECT.get(s, s)
    s = s.lstrip("̃̊").rstrip("꜀꜄⁻")
    s = unicodedata.normalize("NFC", s)
    s = s.translate(str.maketrans(REPLACEMENTS))
    s = re.sub(r"(?<=[lr])'|(?<=[ɯʔm])'$", "", s)
    for a, b in MARKS.values():
        s = s.replace(a, b)
    return s.translate(str.maketrans("ḷṃṇ", "lmn"))
