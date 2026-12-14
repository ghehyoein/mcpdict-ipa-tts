import re
import unicodedata

VOWELS = "aeiouyɑɐɒæɛəɘɚɜɞɤɨɪɔɵøœɶʊʌʉɯɝʏɿᴇʅʯʮᴀ"
OPEN = {"[": "]", "［": "］", "(": ")", "（": "）"}
CLOSE = set(OPEN.values())
MODIFIERS = "ʰʱʲʷˠˤːˑ˞ʼᶹᵝᶽᶨᶾᵛᶻᶠˣⁿᵑᵐᵇᵈᶢᵍᵗˡⱼ"


def has_nucleus(text):
    return any(c in VOWELS + "̩̍" for c in text)


class NoNucleus(ValueError):
    pass


def baxter_forms(raw):
    main, sep, gloss = raw.partition(" ")
    match = re.search(r"［n\|ŋ］|\[n\|ŋ\]", main)
    if not match:
        return [raw]
    return [main[:match.start()] + c + main[match.end():] + sep + gloss for c in ("n", "ŋ")]


def project(raw, *, bs=False):
    text = raw.strip()
    notes = []
    if bs:
        main, sep, gloss = text.partition(" ")
        if sep:
            gloss = gloss.strip()
            if not (gloss.startswith("(") and gloss.endswith(")")):
                raise ValueError("未识别的表内说明")
            notes.append("不读注释")
            text = main
        if text == "［ɢ［（r）ə［r］":
            text = "［ɢ］（r）ə［r］"
            notes.append("夤按成对方括号释读")
        stack = []
        for c in text:
            if c in OPEN:
                stack.append(OPEN[c])
            elif c in CLOSE and (not stack or stack.pop() != c):
                raise ValueError("括号不匹配")
        if stack:
            raise ValueError("括号未闭合")
        text = text.translate(str.maketrans("", "", "[]［］"))
    if not text:
        raise ValueError("不确定或多方案，须分开释读")
    out = []
    i = 0
    while i < len(text):
        c = text[i]
        if c in OPEN or c in "CNSA":
            start = i
            i += 1
            if c in OPEN:
                stack = [OPEN[c]]
                while stack and i < len(text):
                    t = text[i]
                    if t in OPEN:
                        stack.append(OPEN[t])
                    elif t in CLOSE and stack.pop() != t:
                        raise ValueError("括号不匹配")
                    i += 1
                if stack:
                    raise ValueError("括号未闭合")
            while i < len(text) and (text[i] in MODIFIERS or unicodedata.combining(text[i])):
                i += 1
            if out and out[-1] == "ˀ":
                out.pop()
            if c == "A":
                out.append("A")
                notes.append("A 留空")
            else:
                notes.append("略去 " + text[start:i])
            continue
        if c in CLOSE or c in "?？*~|/" or c.isspace() or c.isascii() and c.isupper():
            raise ValueError("无法唯一释读")
        out.append(c)
        i += 1
    s = "".join(out)
    if "A" in s and re.search(r"ə[.．－·-]", s):
        s = re.sub(r"ə(?=[.．－·-])", "", s)
        notes.append("略去前缀弱元音")
    if bs:
        s = re.sub("〈([a-zŋɡ]+)〉", r"\1", s)
    if re.search(r"[.．－·-]", s):
        stem = re.sub(r"[－-]s$", "", s)
        main = re.split("[.．－·-]", stem)[-1]
        if not has_nucleus(main) and "A" not in main:
            raise NoNucleus("无确定主音节韵核，静音")
        notes.append("保留已知音段，不为边界补音")
        s = re.sub("[.．－·-]", "", s)
    if not has_nucleus(s) and "A" not in s:
        raise NoNucleus("无确定韵核，静音")
    if s[0] in MODIFIERS or unicodedata.combining(s[0]):
        raise ValueError("附标缺少音段")
    return s, "；".join(notes)


def prepare(text):
    if not re.search(r"[CNSA\[\]［］()（）．·－?？]", text):
        return text
    if re.search(r"\s[（(]", text):
        raise ValueError("含文字注释，请从字表选择读音")
    projected = []
    for token in (form for word in text.split() for form in baxter_forms(word)):
        if re.search(r"[CNSA\[\]［］()（）．·－?？]", token):
            try:
                token = project(token, bs="［" in token or "[" in token)[0]
            except NoNucleus:
                if not re.search(r"[CNSA\[［(（]", token):
                    raise
                continue
        projected.append(token)
    return " ".join(projected)
