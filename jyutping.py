import re

ONSETS = {
    "": "",
    "b": "p",
    "p": "pʰ",
    "m": "m",
    "f": "f",
    "d": "t",
    "t": "tʰ",
    "n": "n",
    "l": "l",
    "g": "k",
    "k": "kʰ",
    "ng": "ŋ",
    "h": "h",
    "gw": "kʷ",
    "kw": "kʷʰ",
    "w": "w",
    "z": "ts",
    "c": "tsʰ",
    "s": "s",
    "j": "j",
}
NUCLEI = {
    "aa": "a",
    "a": "ɐ",
    "e": "ɛ",
    "i": "i",
    "o": "ɔ",
    "oe": "œ",
    "eo": "ɵ",
    "u": "u",
    "yu": "y",
}
RHYMES = {
    "aa": "- i u m n ng p t k",
    "a": "- i u m n ng p t k",
    "e": "- i u m n ng p t k",
    "i": "- u m n ng p t k",
    "o": "- i u n ng t k",
    "oe": "- ng t k",
    "eo": "i n t",
    "u": "- i n ng t k",
    "yu": "- n t",
}
FINALS = {"m": "m̩", "ng": "ŋ̍"}
for vowel, endings in RHYMES.items():
    for ending in endings.split():
        tail = "" if ending == "-" else ending
        quality = NUCLEI[vowel]
        if tail in ("ng", "k"):
            quality = {"i": "ɪ", "u": "ʊ"}.get(vowel, quality)
        FINALS[vowel + tail] = quality + ("ŋ" if tail == "ng" else tail)
FINALS.update(ei="ei", ou="ou", eoi="ɵy")
EXTRA = {"a", "et", "en", "oet"}


def hong_kong(word):
    m = re.fullmatch("([a-z]+)([1-6])", word)
    if m:
        base, tone = m.groups()
        for i in range(min(2, len(base) - 1) + 1):
            onset, rhyme = base[:i], base[i:]
            if onset not in ONSETS or rhyme not in FINALS:
                continue
            if rhyme.endswith(("p", "t", "k")):
                tone = {"1": "7", "3": "8", "6": "9"}.get(tone, tone)
            return ONSETS[onset] + FINALS[rhyme], tone, rhyme in EXTRA
    raise ValueError("未识别的粤拼")
