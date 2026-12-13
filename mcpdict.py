import argparse
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from certain import has_nucleus, project
from kf_ipa_synth.phonetics import (
    _MANDARIN_FINALS_NARROW,
    mandarin_pinyin_to_narrow_ipa,
)
from render import VOICES, Reader, norm, save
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

    @property
    def ipa(self):
        if not self.segment:
            raise ValueError(self.note or "跳过未定拟音")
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
    if name == "鶴山沙坪" and s == "ʔa,ɐ":
        return ["ʔa", "ɐ"]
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


def readings(name, raw, tones):
    if name in EAST:
        yield from convert(name, raw, tones, Reading)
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
        for i, original in enumerate(forms):
            scheme = ("後期" if i else "本音") if name == "鄭張上古" else name
            try:
                segment, note = project(original, bs=name == "白－沙上古")
            except ValueError as exc:
                segment, note = "", str(exc)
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
    if name not in MULTI and raw.endswith("?"):
        raise ValueError("原表存疑，跳过")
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
        category = value = ""
        if key and key in tones:
            value, _, _, label, *_ = tones[key]
            category = key + label
            if value and not re.fullmatch("[1-5]+", value):
                explanation += "调值未定，仅读音段"
                value = ""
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
            raise ValueError("无确定韵核")
        if not key and segment in {"m", "n"}:
            segment += "̩"
        normalized = local_form(name, segment)
        if normalized != segment:
            explanation += "原表记号规范化"
        options = (
            variants(name, normalized) if any(c in normalized for c in "~>,") else [normalized]
        )
        for j, part in enumerate(options, 1):
            tag = f"{scheme}-{j}" if len(options) > 1 else scheme
            yield Reading(tag, s, part, category, value, explanation + mark)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("table")
    p.add_argument("char")
    p.add_argument("--scheme")
    p.add_argument("--row", type=int, help="同字按表中次序从 1 起")
    p.add_argument("--pitch", help="用户指定的演示调值")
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
        if not item.segment:
            p.error(item.note)
        try:
            reader.segments(item.segment)
        except ValueError as e:
            p.error(str(e))
        if args.pitch is not None and not re.fullmatch("[1-5]+", args.pitch):
            p.error("演示调值限 1–5")
        ipa = item.segment + (args.pitch or item.contour)
        print("自定演示" if args.pitch else "合成", ipa)
        save(args.wav, reader.synth(ipa))


if __name__ == "__main__":
    main()
