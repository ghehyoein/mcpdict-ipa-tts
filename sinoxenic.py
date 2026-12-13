import re

JAPAN = {"日語吳音", "日語漢音", "日語唐音", "日語慣用音", "日語未歸類字音"}
EAST = JAPAN | {"越南", "朝鮮", "中世朝鮮", "日語近世唐音"}
VI_ONSETS = {
    "b": "ɓ",
    "c": "k",
    "ch": "tɕ",
    "d": "z",
    "dd": "ɗ",
    "g": "ɣ",
    "gh": "ɣ",
    "gi": "z",
    "h": "h",
    "k": "k",
    "kh": "x",
    "l": "l",
    "m": "m",
    "n": "n",
    "ng": "ŋ",
    "ngh": "ŋ",
    "nh": "ɲ",
    "p": "p",
    "ph": "f",
    "q": "k",
    "r": "z",
    "s": "s",
    "t": "t",
    "th": "tʰ",
    "tr": "tɕ",
    "v": "v",
    "x": "s",
    "": "",
}
VI_NUCLEI = {
    "a": "aː",
    "aa": "ə",
    "aau": "əw",
    "aay": "əi",
    "ai": "aːi",
    "ao": "aːw",
    "aw": "a",
    "ee": "e",
    "eeu": "ew",
    "eo": "ɛw",
    "i": "i",
    "ia": "iaː",
    "iee": "iə",
    "ieeu": "iəw",
    "o": "ɔ",
    "oa": "uaː",
    "oai": "uaːi",
    "oaw": "ua",
    "oe": "uɛ",
    "oo": "o",
    "ooi": "oi",
    "ow": "əː",
    "owi": "əːi",
    "u": "u",
    "ua": "uaː",
    "uaa": "uə",
    "uai": "uaːi",
    "uaw": "ua",
    "uee": "ue",
    "ui": "ui",
    "uoo": "uə",
    "uooi": "uəi",
    "uw": "ɨ",
    "uwa": "ɨaː",
    "uwow": "ɨə",
    "uwu": "ɨw",
    "uy": "ui",
    "uyee": "uiə",
    "y": "i",
    "yee": "iə",
    "yeeu": "iəw",
}
VI_CODAS = {
    "": "",
    "p": "p",
    "t": "t",
    "c": "k",
    "ch": "k̟",
    "nh": "ŋ̟",
    "ng": "ŋ",
    "m": "m",
    "n": "n",
}
KO_ONSETS = {
    "": "",
    "g": "k",
    "kk": "k͈",
    "n": "n",
    "d": "t",
    "r": "ɾ",
    "m": "m",
    "b": "p",
    "s": "s",
    "ss": "s͈",
    "j": "tɕ",
    "ch": "tɕʰ",
    "k": "kʰ",
    "t": "tʰ",
    "p": "pʰ",
    "h": "h",
}
KO_VOWELS = {
    "a": "a",
    "ae": "ɛ",
    "e": "e",
    "eo": "ʌ",
    "eu": "ɯ",
    "i": "i",
    "o": "o",
    "oe": "ø",
    "u": "u",
    "ui": "ɰi",
    "wa": "wa",
    "wae": "wɛ",
    "we": "we",
    "wi": "y",
    "wo": "wo",
    "ya": "ja",
    "yae": "jɛ",
    "ye": "je",
    "yeo": "jʌ",
    "yo": "jo",
    "yu": "ju",
}
KO_ENDS = {"": "", "k": "k", "n": "n", "l": "l", "m": "m", "p": "p", "ng": "ŋ"}


def parts(word, onsets, nuclei, codas):
    for onset in sorted(onsets, key=len, reverse=True):
        if word.startswith(onset):
            for coda in codas:
                if word.endswith(coda):
                    body = word[len(onset) : len(word) - len(coda)]
                    if body in nuclei:
                        return onsets[onset], nuclei[body], codas[coda]
    raise ValueError("未识别的域外音节")


def vietnamese(s):
    mark = s[-1:] if s and s[-1] in "frxsj" else ""
    onset, vowel, coda = parts(s.removesuffix(mark), VI_ONSETS, VI_NUCLEI, VI_CODAS)
    if coda in ("p", "t", "k", "k̟"):
        if mark not in ("s", "j"):
            raise ValueError("入声调号不明")
        tone = "7" if mark == "s" else "8"
        if coda == "k" and vowel.endswith(("u", "o", "ɔ")):
            coda = "kp"
    else:
        tone = str(1 + "_frxsj".index(mark or "_"))
    return onset + vowel + coda, tone


def korean(s):
    return "".join(parts(s, KO_ONSETS, KO_VOWELS, KO_ENDS))


def japanese(s):
    out = []
    while s:
        m = re.match(r"(ts|[kstnhmrgzdbpw]y?|f|y)?([aiueo])", s)
        if m:
            onset = m[1] or ""
            vowel = m[2]
            if onset == "t" and vowel == "u":
                onset = "ts"
            elif onset == "h" and vowel == "u":
                onset = "f"
            elif onset == "d" and vowel == "u":
                onset = "dz"
            elif onset.rstrip("y") in {"s", "t", "z", "d"} and (
                vowel == "i" or onset.endswith("y")
            ):
                onset = {"s": "ɕ", "t": "tɕ", "z": "ʑ", "d": "dʑ"}[onset[0]]
            else:
                onset = onset.translate(str.maketrans("gry", "ɡɾj"))
            out.append(onset + vowel)
            s = s[m.end() :]
        elif s[0] in "nq" and out:
            out.append("n" if s[0] == "n" else "ʔ")
            s = s[1:]
        else:
            raise ValueError("未识别的日语音拍")
    if not out:
        raise ValueError("缺少日语音拍")
    return "".join(out)


def convert(name, raw, tones, reading):
    if name == "越南":
        segment, key = vietnamese(raw)
        if key not in tones:
            raise ValueError("缺少越南调类")
        value, _, _, label, *_ = tones[key]
        if not re.fullmatch("[1-5]+", value):
            raise ValueError("缺少越南调值")
        yield reading(name, raw, segment, key + label, value, "按音典汉越音转写")
    elif name in {"日語近世唐音", "中世朝鮮"}:
        if not re.fullmatch("[aehijkmnoprstuwzŋəɨʰ]+", raw) and name == "中世朝鮮":
            raise ValueError("未识别的中世朝鲜音")
        if name == "日語近世唐音" and not re.fullmatch(
            "[abdehijkmnoprstvwyzçŋǝɕəɡɯɰɴɸʑʔʰː˞]+", raw
        ):
            raise ValueError("未识别的近世唐音")
        note = "原表音标，未注调值"
        if raw == "ʔ":
            note += "。只有喉塞，单放近乎无声"
        yield reading(name, raw, raw.replace("ǝ", "ə"), note=note)
    else:
        form = raw
        if name in JAPAN and re.fullmatch(r"\*\*[a-z()]+\*\*|`[a-z()]+`", form):
            form = form.strip("*`")
        m = re.fullmatch(r"([a-z]+)(?:\(([a-z]+)\))?", form)
        if not m:
            raise ValueError("域外转写格式不明")
        if name == "朝鮮":
            yield reading(name, raw, korean(m[1]), note="本音，未注调值")
            if m[2]:
                yield reading("頭音法則", raw, korean(m[2]), note="韩国头音法则，未注调值")
        else:
            note = "按现代假名遣转写，未注音高重音"
            if m[2]:
                note += "。历史假名遣 " + m[2] + " 不另读"
            if "tye" in m[1]:
                note += "。tye 按チェ近似"
            yield reading(name, raw, japanese(m[1]), note=note)
