import argparse
import json
import re
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from approximation import DONGKENG, TABLES, approximate
from certain import NoNucleus, baxter_forms, has_nucleus, project
from jyutping import hong_kong
from kf_ipa_synth.phonetics import (
    _MANDARIN_FINALS_NARROW,
    mandarin_pinyin_to_narrow_ipa,
)
from prosody import literal_word_forms, select_tone, select_tones, tone_pair
from render import VOICES, Reader, norm, save, silence
from sinoxenic import EAST, convert


def pinyin(s):
    if s in ("ea", "yai"):
        return {"ea": "ɛ", "yai": "jai"}[s]
    if s in ("ê", "yo"):
        return {"ê": "ɛ", "yo": "jo"}[s]
    if not re.fullmatch("[a-zü]+", s):
        raise ValueError("非单音节拼音")
    if s.startswith(("y", "w")):
        final = (
            "v" + s[2:]
            if s.startswith("yu")
            else s[1:]
            if s.startswith(("yi", "wu"))
            else ("i" if s[0] == "y" else "u") + s[1:]
        )
        if final not in _MANDARIN_FINALS_NARROW:
            raise ValueError("未登记拼音韵母")
    initial, finals = mandarin_pinyin_to_narrow_ipa(s)
    if not finals:
        raise ValueError("缺少拼音韵母")
    return (initial or "") + "".join(finals)


GY = [
    "高本漢",
    "王力1957",
    "王力1985",
    "李榮",
    "邵榮芬",
    "蒲立本",
    "鄭張尚芳",
    "潘悟雲2000",
    "潘悟雲2013",
    "潘悟雲2023",
    "unt2026RTR",
    "unt2026ATR",
    "unt通俗擬音",
    "msoeg",
]
MULTI = {
    "中唐": ["unt", "辛克"],
    "中原音韻": ["楊耐思", "寧繼福", "薛鳳生音位", "unt音位", "unt"],
}
OLD = {"白－沙上古", "文獻上古", "鄭張上古"}


@dataclass(frozen=True)
class Reading:
    scheme: str
    original: str
    segment: str
    category: str = ""
    contour: str = ""
    note: str = ""
    silent: bool = False
    sequence: tuple = ()
    sandhi: str = ""
    sandhi_sequence: tuple = ()

    def pronunciation(self, sandhi=False):
        if sandhi and self.sandhi_sequence:
            return " ".join(self.sandhi_sequence)
        if sandhi and self.sandhi:
            return self.segment + self.sandhi
        return self.ipa

    def audio(self, reader, pitch=None, *, sandhi=False):
        if self.silent:
            return silence()
        if not self.segment:
            raise ValueError(self.note)
        if pitch is not None:
            value = select_tone(pitch, sandhi)
            return reader.synth(" ".join(s + value for s in self.segment.split()))
        return reader.synth(self.pronunciation(sandhi))

    @property
    def ipa(self):
        if not self.segment:
            raise ValueError(self.note or "跳过未定拟音")
        if self.sequence:
            return " ".join(self.sequence)
        return self.segment + self.contour


def entries(path):
    with path.open(encoding="utf-8-sig") as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            char, raw, *_ = line.rstrip("\r\n").split("\t")
            if raw.strip():
                yield char, raw.strip()


def variants(name, s):
    if name in {"安岳大平", "寧遠中和", "樅陽陳瑶湖"}:
        pair = re.fullmatch(r"(n~l|l~n|l~ȵ|z~dʒ|f~pʰ)(.+)", s)
        if pair and has_nucleus(pair[2]):
            return [p + pair[2] for p in pair[1].split("~")]
    if name == "上栗" and s.endswith("ien~ŋ"):
        return [s[:-2], s[:-3] + "ŋ"]
    if name in {"湯陰宜溝南", "淇縣高村"} and s == "ɚ~ɭ":
        return ["ɚ", "ɭ̩"]
    if name == "余慶" and s.count(">") == 1:
        before, after = s.split(">")
        if has_nucleus(before) and has_nucleus(after):
            return [before, after]
    if name == "鶴山沙坪" and s in {"ʔa,ɐ", "tut,yt", "hau,ɐu"}:
        return s.split(",")
    if "~" in s and all(has_nucleus(p) for p in s.split("~")):
        return s.split("~")
    return [s]


def local_form(name, s):
    if name == "中山庫充" and s == "ŋsyll.":
        return "ŋ̍"
    if name in {"安仁", "新邵巨口鋪"} and norm(s) == "ṇ":
        return "n̩"
    if name in {"赤水", "武隆", "仙居白塔"} and s in ("̩ɭ̩", "̍ŋ̍"):
        return s[1:]
    if name in {"南寧粟村", "浦北白石水"} and s.startswith(("tʰʰ", "tʃʰʰ")):
        return s.replace("ʰʰ", "ʰ", 1)
    if name == "安寧":
        return s.replace("ɔ̜̜", "ɔ̜")
    if name == "曲靖":
        return s.rstrip("-=")
    return s


def compound(name, raw, parts, tones):
    units = []
    for part in parts:
        if not part or part == raw:
            raise ValueError("音节边界不明")
        choices = list(readings(name, part, tones))
        if len(choices) != 1 or not choices[0].segment:
            raise ValueError("多音节读法未定")
        units.append(choices[0])
    return Reading(
        name,
        raw,
        " ".join(x.segment for x in units),
        " ".join(x.category for x in units),
        " ".join(x.contour for x in units) if all(x.contour for x in units) else "",
        "分音节转写 " + " ".join(dict.fromkeys(x.note for x in units if x.note)),
        sequence=tuple(x.ipa for x in units),
        sandhi_sequence=tuple(x.pronunciation(True) for x in units)
        if any(x.sandhi for x in units)
        else (),
    )


def readings(name, raw, tones):
    if name in {"固原", "禹州"}:
        raw = raw.replace("ε", "ɛ")
    if name == "固原":
        raw = raw.replace("nɛi:", "nɛiː")
    if name == "羅田勝利":
        raw = raw.replace("Ǿ", "").replace("Ǿ", "")
    if name == "松桃" and re.search(r"[0-9] 1$", raw):
        raw = raw[:-2]
    if name == "臨武鎮南":
        raw = re.sub(r"ɑ\s+1\b", "ɑ1", raw)
    if name == "禹州":
        raw = re.sub(r"r\s+0d$", "r0d", raw)
        raw = re.sub(r"(?<=r1)\s+0d$", "", raw)
    if name not in OLD and name not in MULTI and name not in EAST and name != "廣韻":
        forms = literal_word_forms(raw, tones)
        for form in forms:
            base = select_tones(form, False)
            changed = select_tones(form, True)
            yield Reading(
                name, raw, re.sub(r"[0-6]+", "", base),
                contour=" ".join(re.findall(r"[0-6]+", base)),
                sequence=tuple(base.split()),
                sandhi_sequence=tuple(changed.split()) if changed != base else (),
            )
        if forms:
            return
        parts = raw.split()
        if len(parts) > 1 and all(re.fullmatch(r"[^0-9/()（）]+(?:[0-9]+[a-z]?)?", p) for p in parts):
            yield compound(name, raw, parts, tones)
            return
    if name == "國語" and raw == "q":
        yield Reading(name, raw, "tɕʰ", note="国语注音 ˙ㄑ")
        return
    if name == "高雄" and raw == "hngh":
        yield Reading(name, raw, "hŋ̍ʔ", note="台罗近似，未标调值")
        return
    if name == "東莞東坑" and raw in DONGKENG:
        for i, form in enumerate(DONGKENG[raw], 1):
            for item in readings(name, form, tones):
                yield replace(item, scheme=f"{name}-{i}", original=raw, note="近似，按原表顺序配对")
        return
    if name in EAST:
        yield from convert(name, raw, tones, Reading)
        return
    if name in {"香港", "普通話", "南寧", "南寧亭子"} and re.search(r"[0-9]-.+", raw):
        yield compound(name, raw, raw.split("-"), tones)
        return
    if name in {
        "揚州",
        "1900梅惠",
        "建陽連墩",
        "劍川金華白語",
        "碧江洛本卓白語",
        "蘭坪營盤白語",
        "蘭坪大華白語",
    } and re.fullmatch(r"(?:[^0-9/\s?]+[0-9]+){2,}", raw):
        yield compound(name, raw, re.findall(r"[^0-9]+[0-9]+", raw), tones)
        return
    if name == "香港":
        segment, key, extra = hong_kong(raw)
        if key not in tones:
            raise ValueError("粤拼调类缺失")
        value, _, _, label, *_ = tones[key]
        yield Reading(
            name, raw, segment, key + label, value, "粤拼韵母近似" if extra else "粤拼转写"
        )
        return
    if name == "廣韻":
        fields = raw.split("/")
        if len(fields) != 24 or not fields[18] or fields[18][-1] not in "平上去入":
            raise ValueError("廣韻列或调类异常")
        tone = fields[18][-1]
        for i, (scheme, original) in enumerate(zip(GY, fields[4:18])):
            s = norm(original)
            if i in (10, 11, 12):
                expected = {"上": "́", "去": "̀"}.get(tone, "")
                if "".join(re.findall("[́̀]", s)) != expected:
                    raise ValueError("调类与拟音上的符号冲突")
                if expected:
                    s = s.replace(expected, "")
            yield Reading(scheme, original, s, tone)
        return
    if name in OLD:
        forms = raw.partition("〚")[0].split("/") if name == "鄭張上古" else [raw]
        if name == "白－沙上古":
            forms = baxter_forms(raw)
        for i, form in enumerate(forms):
            original = raw if name == "白－沙上古" else form
            scheme = ("後期" if i else "本音") if name == "鄭張上古" else name
            if name == "白－沙上古" and len(forms) > 1:
                scheme += str(i + 1)
            try:
                if name == "鄭張上古" and original in {"ɡren*", "spʰrins?"}:
                    form = original[:-1]
                segment, note = project(form, bs=name == "白－沙上古")
                if name == "鄭張上古" and form != original:
                    note = "近似，原表存疑；" + note
            except NoNucleus as exc:
                yield Reading(scheme, original, "", note=str(exc), silent=True)
                continue
            except ValueError as exc:
                if original.endswith(("?", "？", "*")):
                    yield Reading(scheme, original, "", note="拟音存疑，静音", silent=True)
                    continue
                if name == "白－沙上古" and original.count("［") > original.count("］"):
                    yield Reading(scheme, original, "", note="未定范围不完整，静音", silent=True)
                    continue
                segment, note = "", str(exc)
            if segment == "A":
                yield Reading(scheme, original, "", note="只剩 A，静音", silent=True)
                continue
            if name == "鄭張上古" and segment:
                clean = approximate(name, segment)
                if clean != segment:
                    note += "近似，省略未定附标"
                    segment = clean
            yield Reading(scheme, original, segment, note=note)
        return
    if name == "老國音" and not re.search("[0-9]", raw):
        yield Reading(name, raw, raw, "輕聲", note="原表省略轻声编号，未指定调值")
        return
    note = ""
    if name == "中原音韻" and re.fullmatch(r"\*\*[^*]+\*\*", raw):
        note = "原表加粗，保留派调标记"
        raw = raw[2:-2]
    if name == "西儒耳目資" and re.fullmatch(r"`[^`]+`", raw):
        note = "原表灰字，非口语实读"
        raw = raw[1:-1]
    if name in {"1792宜興", "分韻撮要", "1600福州", "蘇州評彈"}:
        raw = re.sub(r"〚[^〚〛]*〛$", "", raw)
    if name == "東干甘肅話":
        raw = re.sub(r"/[А-Яа-яЁёҮүҖҗҢңӘәЎўҒғ]+$", "", raw)
    if name not in MULTI and ("?" in raw or "？" in raw):
        if "/" in raw:
            for index, option in enumerate(raw.split("/"), 1):
                if not option:
                    continue
                for item in readings(name, option, tones):
                    yield replace(item, scheme=f"{name}-{index}")
        else:
            plain = re.sub(r"[（(][?？][）)]|[?？]", "", raw)
            if not plain or not plain.strip("0123456789"):
                yield Reading(name, raw, "", note="缺少音段，静音", silent=True)
            else:
                for item in readings(name, plain, tones):
                    yield replace(item, original=raw, note="略去问号；" + item.note)
        return
    if name == "象山爵溪" and raw == "pʰ53变调襻纽~ᴇ5":
        yield Reading(
            name,
            raw,
            "pʰ ᴇ",
            contour="53 5",
            sequence=("pʰ53", "ᴇ5"),
            note="仅读原字段中的两段记音",
        )
        return
    if name == "象山爵溪" and "变调" in raw:
        yield Reading(name, raw, "", note="变调说明混入音标，静音", silent=True)
        return
    if name == "南雄" and re.fullmatch(r"[^()]+\)[0-9]+", raw):
        raw = raw.replace(")", "")
        note += "近似，忽略单个右括号"
    if name == "中山小欖" and re.fullmatch(r"\*(?:ŋ̍|m̩)[0-9]", raw):
        raw = raw[1:]
        note += "近似，忽略前置星号"
    if name == "蒼南蒲門" and raw.endswith("<"):
        raw = raw[:-1]
        note += "近似，忽略附号"
    if name == "澳門水上話" and raw == "liu7b1":
        yield Reading(name, raw, "liu", note="近似，调类未定")
        return
    if name == "靖安中源" and raw == "ti42ɛi5":
        yield Reading(name, raw, "tiɛi", note="近似，音节边界和调类未定")
        return
    if name == "東莞東坑" and "/" in raw and any(not has_nucleus(z) for z in raw.split("/")):
        yield Reading(name, raw, "", note="声韵组合未定，静音", silent=True)
        return
    if name == "1860新安" and re.fullmatch(r"`ȵ``[^`]+`", raw):
        raw = raw.replace("`", "")
        note += "忽略排版符号"
    if name == "連城姑田":
        raw = raw.replace(" ", "")
    if name == "上杭梨嶺" and raw == "ŋ6~əŋ6":
        raw = "ŋ6/əŋ6"
    if name in {"柳林郝家津", "增城", "汕頭"} and "/" in raw:
        raw = "/".join(p for p in raw.split("/") if p)
        note += "忽略空方案"
    if (
        name in {"無錫", "東莞萬江", "東莞田饒步", "臺灣詔安腔", "臺中東勢", "臺灣南四縣腔"}
        and raw.endswith(("+", "@"))
        and not re.search("[0-9]", raw)
    ):
        note += "又读" if raw.endswith("+") else "训读"
        raw = raw[:-1]
    if name == "1851寧波" and raw == "ʔm":
        yield Reading(name, raw, "ʔm̩", note="近似成音节鼻音")
        return
    if name == "1890新會" and raw == "kʰút":
        yield Reading(name, raw, "kʰut", note="近似，未定调值")
        return
    if (
        name not in MULTI
        and raw.endswith(("*", "+", "@", "/", "\\"))
        and re.search(r"[0-9][a-z]?.$", raw)
    ):
        note += {"*": "俗读", "+": "又读", "@": "训读", "/": "书面读音", "\\": "口语读音"}[raw[-1]]
        raw = raw[:-1]
    if name == "揚州" and raw.endswith("(鄉)"):
        note += "乡音"
        raw = raw[:-3]
    fields = raw.split("/")
    if name in {"蘇州東村", "古浪"} and len(fields) >= 2 and all(k in tones for k in fields[1:]):
        first = re.fullmatch(r"([^0-9]+)([0-9]+[a-z]?)", fields[0])
        if first and first[2] in tones:
            fields[1:] = [first[1] + k for k in fields[1:]]
            note += "同音段分调"
    if name not in MULTI and len(fields) > 1:
        if not all(re.fullmatch(r"[^0-9\s/?*]+(?:[0-9]+[a-z]?)?[-=]?", f) for f in fields):
            raise ValueError("多方案需按来源解释")
        schemes = [f"{name}-{i + 1}" for i in range(len(fields))]
    else:
        schemes = MULTI.get(name, [name])
    if len(fields) != len(schemes):
        raise ValueError("多方案需按来源解释")
    for scheme, s in zip(schemes, fields):
        m = re.fullmatch(r"([^0-9\s/?*+@()]+?)([0-9]+[a-z]?)?([-=]?)", s)
        if not m:
            raise ValueError("记音格式或附注未定")
        segment, key, mark = m.groups()
        explanation = note
        category = value = changed = ""
        if key and key in tones:
            value, _, _, label, *_ = tones[key]
            category = key + label
            if value:
                try:
                    value, changed = tone_pair(value)
                except ValueError:
                    explanation += "调值未定，仅读音段"
                    value = ""
                if changed and not value:
                    explanation += "仅有变调"
        elif name in MULTI or name in {"盛唐", "北宋", "蒙古字韻"}:
            raise ValueError("调类缺失或未登记")
        else:
            category = key or ""
            explanation += "调类未登记，仅读音段" if key else "未注调值"
        if name in ("普通話", "國語"):
            segment = pinyin(segment)
            explanation += "按普通话拼音规则近似转写，未校准地区差别"
        if (
            not key
            and not has_nucleus(segment)
            and segment not in {"m", "n", "ŋ", "ŋsyll.", "ṁ", "ṅ", "ŋ̇"}
        ):
            if segment in {
                "l",
                "t",
                "k",
                "d",
                "ɬ",
                "ʐ",
                "r",
                "ʂ",
                "z",
                "ȵ",
                "ɭ",
                "ʔ",
                "ʐl",
                "tl",
                "tɕ̃",
                "tʂʰ",
                "hm",
            }:
                yield Reading(scheme, s, segment, note=explanation + "按原音段，不补韵核")
                continue
            yield Reading(scheme, s, "", note="无确定韵核，静音", silent=True)
            continue
        if not key and segment in {"m", "n"}:
            segment += "̩"
        normalized = local_form(name, segment)
        if normalized != segment:
            explanation += "原表记号规范化"
        if name in TABLES:
            plain = approximate(name, normalized)
            if plain != normalized:
                explanation += f"近似 {normalized} → {plain}"
                normalized = plain
        options = (
            variants(name, normalized) if any(c in normalized for c in "~>,") else [normalized]
        )
        for j, part in enumerate(options, 1):
            tag = f"{scheme}-{j}" if len(options) > 1 else scheme
            yield Reading(tag, s, part, category, value, explanation + mark, sandhi=changed)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("table")
    p.add_argument("char")
    p.add_argument("--scheme")
    p.add_argument("--row", type=int, help="同字按表中次序从 1 起")
    p.add_argument("--pitch", help="用户指定的演示调值")
    p.add_argument("--sandhi", action="store_true")
    p.add_argument("--wav", type=Path)
    p.add_argument("--voice", choices=VOICES, default="light")
    args = p.parse_args()
    meta = json.loads((args.directory / "_詳情.json").read_text("utf8"))
    name = args.table
    if name not in meta or Path(name).name != name:
        p.error("未知字表")
    tones = meta[name]["聲調"]
    if isinstance(tones, str):
        tones = json.loads(tones)
    reader = Reader(voice=args.voice)
    chosen = []
    row = 0
    for char, raw in entries(args.directory / (name + ".tsv")):
        if char != args.char:
            continue
        row += 1
        if args.row is not None and args.row != row:
            continue
        try:
            options = list(readings(name, raw, tones))
        except ValueError as e:
            p.error(f"{raw} {e}")
        for item in options:
            if args.scheme and item.scheme != args.scheme:
                continue
            info = dict(row=row, raw=raw, **asdict(item))
            try:
                reader.segments(item.segment)
                info["ipa"] = item.pronunciation(args.sandhi)
                if args.sandhi and (item.sandhi or item.sandhi_sequence):
                    info["status"] = "表内变调"
                else:
                    info["status"] = "表内调值" if item.contour else "仅音段"
            except ValueError as e:
                info["status"] = str(e) if item.segment else item.note
            print(json.dumps(info, ensure_ascii=False))
            chosen.append(item)
    if not chosen:
        p.error("无匹配记录")
    if args.wav:
        if len(chosen) != 1:
            p.error("请用 --row 和 --scheme 指明唯一读音")
        item = chosen[0]
        try:
            samples = item.audio(reader, args.pitch, sandhi=args.sandhi)
        except ValueError as e:
            p.error(str(e))
        if item.silent:
            print("静音", item.note)
        elif args.pitch:
            value = select_tone(args.pitch, args.sandhi)
            print("自定演示", " ".join(s + value for s in item.segment.split()))
        else:
            print("合成", item.pronunciation(args.sandhi))
        save(args.wav, samples)


if __name__ == "__main__":
    main()
