import re
import unicodedata

import numpy as np

from certain import VOWELS, has_nucleus
from kf_ipa_synth.phonetics import is_ipa_stop, is_ipa_voiced
from modifiers import AFFRICATES as EXTRA_AFFRICATES
from modifiers import NASALS, actions_for

BASE_HZ = 176
GAP_FRAMES = 12
TONE_SYMBOLS = "˩˨˧˦˥⁰¹²³⁴⁵⁶"
TONE_DIGITS = str.maketrans(TONE_SYMBOLS, "123450123456")
AFFRICATES = {
    *EXTRA_AFFRICATES,
    "ts",
    "dz",
    "tʂ",
    "dʐ",
    "tɕ",
    "dʑ",
    "tʃ",
    "dʒ",
    "ȶɕ",
    "ȡʑ",
    "ʈʂ",
    "ɖʐ",
    "tɬ",
    "kx",
    "qχ",
    "pɸ",
    "pf",
    "bv",
}


def tone_pair(value):
    m = re.fullmatch(r"([0-6]*)(?:[-/]([0-6]+))?", value)
    if not m:
        raise ValueError("调值应为 0–6 或以 /、- 分隔的本调和变调")
    return m[1], m[2] or ""


def select_tone(value, sandhi):
    base, changed = tone_pair(value)
    return changed if sandhi and changed else base


def select_tones(text, sandhi):
    text = text.translate(TONE_DIGITS)

    def choose(m):
        return select_tone(m[1], sandhi)

    return re.sub(r"(?<=[^\s0-9/-])([0-6]*[-/][0-6]+)(?=\s|$)", choose, text)


def split_readings(raw):
    text = re.sub(r"\s*/\s*", "/", raw.replace("／", "/")).strip("/")
    depth = start = 0
    forms = []
    for i, c in enumerate(text):
        if c in "(（[［":
            depth += 1
        elif c in ")）]］":
            depth = max(0, depth - 1)
        elif c == "/" and not depth and not text[i + 1:i + 2].translate(TONE_DIGITS).isdigit():
            if i > start:
                forms.append(text[start:i])
            start = i + 1
    if start < len(text):
        forms.append(text[start:])
    return forms


def word_forms(raw):
    text = raw.translate(TONE_DIGITS)
    forms = []
    for part in split_readings(text):
        branches = [""]
        pos = 0
        for group in re.finditer(r"[（(]([^()（）]*)[)）]", part):
            choices = split_readings(group[1])
            if len(choices) < 2 or not all(has_nucleus(c) or c[-1].isdigit() for c in choices):
                continue
            if len(branches) * len(choices) > 32:
                raise ValueError("词表读音组合过多")
            prefix = part[pos:group.start()]
            branches = [s + prefix + " " + c + " " for s in branches for c in choices]
            pos = group.end()
        for branch in branches:
            form = branch + part[pos:]
            units = re.sub(r"(?<=[0-6])(?=[^0-9\s/.,-])", " ", form).split()
            if units:
                forms.append(" ".join(units))
    return forms


def literal_word_forms(raw, tones):
    if any(c in TONE_SYMBOLS for c in raw) or (
        ("(" in raw or "（" in raw) and ("/" in raw or "／" in raw)
    ) or (not tones and re.search(r"[0-6][^0-9].*[0-6]", raw)):
        forms = word_forms(raw)
        if all(
            re.fullmatch(r"[^0-9/()（）\s]+(?:[0-6]+(?:[/-][0-6]+)?)?", unit)
            for form in forms for unit in form.split()
        ):
            return forms
    return []


def creak_windows(tone, attack, end):
    if not tone or "0" not in tone or end <= attack:
        return []
    width = end - attack
    radius = min(2.0, width * 0.25)
    result = []
    for match in re.finditer("0+", tone):
        fraction = (
            (match.start() + match.end() - 1) / (2 * (len(tone) - 1)) if len(tone) > 1 else 0.5
        )
        position = min(width - radius, max(radius, width * fraction))
        result.append((attack + position, radius))
    return result


def creak_envelope(samples, center, radius):
    left = max(0, round((center - radius) * 320))
    right = min(len(samples), round((center + radius) * 320))
    t = (np.arange(left, right) / 320 - center) / radius
    gain = np.interp(
        t,
        [-1, -0.77, -0.54, -0.40, -0.27, -0.12, 0.14, 0.32, 0.48, 0.71, 1],
        [1, 0.86, 0.17, 0.58, 0.23, 0.018, 0.008, 0.35, 0.18, 0.83, 1],
    )
    samples[left:right] *= gain


def interrupted_pitch(tone, n, hz, attack, end):
    positions = np.linspace(attack, max(attack, end - 1), len(tone))
    transition = min(0.25, (positions[-1] - positions[0]) / (2 * len(tone)))
    times, targets = [], []
    for i, d in enumerate(tone):
        if d != "0":
            times.append(positions[i])
            targets.append(hz * 2 ** ((int(d) - 3) / 6))
        elif i and i + 1 < len(tone) and tone[i - 1] != "0" and tone[i + 1] != "0":
            times.extend([positions[i] - transition, positions[i] + transition])
            targets.extend([targets[-1], hz * 2 ** ((int(tone[i + 1]) - 3) / 6)])
    pitch = np.interp(np.arange(n), times, targets) if times else np.full(n, hz, dtype=float)
    for center, radius in creak_windows(tone, attack, end):
        t = (np.arange(n) + 0.5 - center) / radius
        pitch *= np.interp(t, [-1, -0.55, 0, 0.57, 1], [1, 0.79, 0.59, 0.86, 1])
    return pitch


def shape(n, hz, tone, attack, tail, position, count):
    u = np.linspace(0, 1, n)
    first = min(attack, n // 2)
    last = max(first + 1, n - 1 - min(tail, n // 3))
    v = np.clip((np.arange(n) - first) / (last - first), 0, 1)
    if tone:
        if "0" in tone:
            pitch = interrupted_pitch(tone, n, hz, attack, n - tail)
        else:
            targets = [hz * 2 ** ((int(d) - 3) / 6) for d in tone]
            pitch = np.interp(v, np.linspace(0, 1, len(targets)), targets)
        offset = np.interp(u, [0, 0.22, 0.56, 0.8, 1], [0.19, 0.09, 0, -0.08, -0.23])
    else:
        pitch = hz
        offset = np.interp(
            u, [0, 0.18, 0.33, 0.55, 0.79, 1], [0.35, 0.81, 0.74, 0.02, -1.21, -2.25]
        )
    if count > 1:
        offset += 0.20 - 0.52 * position / (count - 1)
    offset += 0.055 * np.sin(2 * np.pi * (np.arange(n) * 0.095 + position * 0.31))
    return np.clip(pitch * 2 ** (offset / 12), 60, 500)


def schedule(r, phones, lengths, add, add_nasal, linked, *, vowel_frames=12):
    actions = actions_for(r, phones)
    if any(a.get("attached") for a in actions):
        lengths = lengths.copy()
        for i, a in enumerate(actions):
            if a.get("attached") and i in lengths:
                if i - 1 in lengths:
                    raise ValueError("重复的长度符号")
                lengths[i - 1] = lengths.pop(i)
        keep = [i for i, a in enumerate(actions) if not a.get("attached")]
        lengths = {j: lengths[i] for j, i in enumerate(keep) if i in lengths}
        phones = [phones[i] for i in keep]
        actions = [actions[i] for i in keep]
    base = [a.get("phone", k) for k, a in zip(phones, actions)]
    vowels = [
        i
        for i, p in enumerate(base)
        if actions[i].get("syllabic") or p[0] in VOWELS or p in ("A", "l̩", "m̩", "n̩", "ɲ̩", "ŋ̍")
    ]
    nucleus = next(
        (i for i in vowels if actions[i].get("length", 1) >= 0.5), vowels[0] if vowels else 0
    )
    end = vowels[-1] if vowels else len(phones) - 1
    checked = end + 1 < len(base) and is_ipa_stop(base[end + 1])
    frame = 0

    def emit(phone, n, **kw):
        nonlocal frame
        if label:
            kw.setdefault("raw_label", label)
        add(phone, max(1, n), **kw)
        frame += max(1, n)

    attack = tail = 0
    for i, (ph, a) in enumerate(zip(base, actions)):
        label = a.get("adjustment", "")
        if a.get("friction"):
            label += ":" + a["friction"]
        if a.get("syllabic"):
            label = "syllable" + ("ʷ" if a.get("rounded") else "") + label
        if i == nucleus:
            attack = frame
        factor = lengths.get(i, 1) * a.get("length", 1)
        if ph == "dʐʱ":
            ph = "dʐ"
            a = dict(a, breathy=True)
        voiced = is_ipa_voiced(ph)
        if a.get("pre"):
            emit("ʔ", 2, is_closure=True, is_voiced=False, raw_label="")
        asp = a.get("asp", False)
        if a.get("prefix"):
            prefix = a["prefix"]
            emit(
                prefix,
                2,
                is_voiced=is_ipa_voiced(prefix),
                is_closure=is_ipa_stop(prefix),
                raw_label="lead",
            )
        if ph == "A":
            emit("sil", GAP_FRAMES, is_sil=True, is_voiced=False)
        elif a.get("reduced"):
            weak = phones[i] in NASALS and i > end
            emit(
                ph,
                2 if weak or i == 0 or ph in "nlmŋ" else 1,
                is_voiced=voiced,
                is_closure=ph == "ʔ",
                raw_label="tail" if weak else "lead",
            )
        elif a.get("syllabic") and ph != "r":
            emit(ph, round((10 if linked else 12) * factor), is_voiced=voiced)
        elif a.get("unreleased"):
            emit(ph, round(3 * factor), is_closure=True, is_voiced=voiced)
        elif ph == "ŋ̍":
            n = round(factor * (14 if linked else 19))
            add_nasal(n)
            emit("ŋ", n, is_voiced=True)
        elif ph in ("l̩", "m̩", "n̩", "ɲ̩"):
            emit(ph[0], round(11 * factor), is_voiced=True)
        elif ph.startswith("ʀ"):
            beats = max(2, round((2 if linked or i > end else 3) * factor))
            emit(ph, 2 * beats + 1, is_voiced=voiced)
        elif ph.startswith("ɾ"):
            emit(ph, max(3, round(3 * factor)), is_voiced=voiced)
        elif ph.startswith("r"):
            beats = max(
                2, round((5 if a.get("syllabic") else 2 if linked or i > end else 3) * factor)
            )
            emit(ph, 2 * beats + 1, is_voiced=voiced)
        elif ph[0] in VOWELS:
            if phones[i] == "i" and not a and i not in lengths:
                if i + 1 == len(phones) or unicodedata.category(phones[i + 1][0]) != "Lm":
                    label = "plain_i"
            frames = 10 if linked else vowel_frames
            if checked:
                frames -= 2
            elif i < end or i + 1 < len(base):
                frames -= 1
            if len(vowels) > 1:
                if i < end and ph[0] in "iuyɨʉɯɪʊʅʯ" and lengths.get(i, 1) == 1:
                    frames = 4 if "length" not in a else 9
                elif i > nucleus and ph[0] in "iuyɯɪʊ":
                    frames = 6 if "length" not in a else 9
                else:
                    frames -= 1
            if a.get("offglide"):
                frames -= 3
            emit(ph, round(frames * factor), is_voiced="̥" not in ph and "̊" not in ph)
        elif ph == "t͡ʃʰ" or ph.rstrip("ʰ") in AFFRICATES:
            stop, fric = ph.replace("͡", "").rstrip("ʰ")
            emit(stop, round(2 * factor), is_closure=True, is_voiced=voiced)
            emit(fric, round(3 * factor), is_release=True, is_voiced=voiced)
            asp = asp or ph.endswith("ʰ")
        elif is_ipa_stop(ph):
            asp = asp or ph.endswith("ʰ")
            stop = ph.rstrip("ʰ")
            if i > end or "̚" in ph or ph.startswith("ʔ"):
                emit(stop, round((3 if i > end else 2) * factor), is_closure=True, is_voiced=voiced)
                if i and base[i - 1] == "A" and not ph.startswith("ʔ") and "̚" not in ph:
                    emit(stop, 1, is_release=True, is_voiced=voiced)
            else:
                emit(
                    stop,
                    round((3 if stop[0] in "ɓɗᶑʄɠʛ" else 2) * factor),
                    is_closure=True,
                    is_voiced=voiced,
                )
                emit(stop, 1, is_release=True, is_voiced=voiced)
        else:
            dur = 4
            if ph[0] in "jwɥɰɹɻr":
                dur = 3
            if ph[0] in "sʃɕʂfxχ" and nucleus == 1:
                dur = 5
            if i < nucleus and nucleus > 1:
                dur = 2 if ph[0] in "jwrɥɰ" else 3
            if i > end and ph[0] in "mnŋɲɴ":
                dur = 5
            if "̥" in ph or "̊" in ph:
                dur = max(4, dur)
            emit(ph, round(dur * factor), is_voiced=voiced)
        if a.get("offglide"):
            emit(a["offglide"], 3, is_voiced=True)
        if a.get("breathy"):
            emit("ɦ", 2, is_voiced=True, is_aspiration=True)
        if asp:
            emit("h", 2, is_aspiration=True, is_voiced=False)
        if i == end:
            tail = frame
    return attack, frame - tail


def finish(samples, spans):
    for i, (start, end, attack, tail) in enumerate(spans):
        clip = samples[start * 320 : end * 320]
        n = len(clip)
        a = np.clip(attack / (end - start), 0.04, 0.34)
        b = np.clip(1 - tail / (end - start), 0.66, 0.89)
        db = np.interp(
            np.linspace(0, 1, n),
            [0, 0.08, a + 0.10, 0.55, b - 0.02, 0.9, 1],
            [-3, -1.5, 0, -0.3, -1.7, -4.5, -12]
            if i == len(spans) - 1
            else [-2, -1, 0, -0.3, -0.7, -1.6, -3.5],
        )
        clip *= 10 ** (db / 20)
    for edge, size in [(samples, 80), (samples[::-1], 320)]:
        n = min(size, len(edge) // 3)
        edge[:n] *= np.sin(np.linspace(0, np.pi / 2, n)) ** 2
