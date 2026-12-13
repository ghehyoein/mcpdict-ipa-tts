import numpy as np

from certain import VOWELS
from kf_ipa_synth.phonetics import is_ipa_stop, is_ipa_voiced

BASE_HZ = 176
AFFRICATES = {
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


def shape(n, hz, tone, attack, tail, position, count):
    u = np.linspace(0, 1, n)
    first = min(attack, n // 2)
    last = max(first + 1, n - 1 - min(tail, n // 3))
    v = np.clip((np.arange(n) - first) / (last - first), 0, 1)
    if tone:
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


def schedule(r, phones, lengths, add, add_nasal, linked):
    actions = [r.history.get(key) or r.gestures.get(key, {}) for key in phones]
    base = [a.get("phone", k) for k, a in zip(phones, actions)]
    vowels = [i for i, p in enumerate(base) if p[0] in VOWELS or p in ("l̩", "m̩", "n̩", "ɲ̩", "ŋ̍")]
    nucleus = next(
        (i for i in vowels if actions[i].get("length", 1) >= 0.5), vowels[0] if vowels else 0
    )
    end = vowels[-1] if vowels else len(phones) - 1
    checked = end + 1 < len(base) and is_ipa_stop(base[end + 1])
    frame = 0

    def emit(phone, n, **kw):
        nonlocal frame
        add(phone, max(1, n), **kw)
        frame += max(1, n)

    attack = tail = 0
    for i, (ph, a) in enumerate(zip(base, actions)):
        if i == nucleus:
            attack = frame
        factor = lengths.get(i, 1) * a.get("length", 1)
        if ph == "dʐʱ":
            ph = "dʐ"
            a = dict(a, breathy=True)
        voiced = is_ipa_voiced(ph)
        if a.get("pre"):
            emit("ʔ", 2, is_closure=True, is_voiced=False)
        asp = a.get("asp", False)
        if ph == "ŋ̍":
            n = round(factor * (14 if linked else 19))
            add_nasal(n)
            emit("ŋ", n, is_voiced=True)
        elif ph in ("l̩", "m̩", "n̩", "ɲ̩"):
            emit(ph[0], round(11 * factor), is_voiced=True)
        elif ph.startswith("ɾ"):
            emit(ph, max(3, round(3 * factor)), is_voiced=voiced)
        elif ph.startswith("r"):
            beats = max(2, round((2 if linked or i > end else 3) * factor))
            emit(ph, 2 * beats + 1, is_voiced=voiced)
        elif ph[0] in VOWELS:
            frames = 10 if linked else 12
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
            else:
                emit(stop, round(2 * factor), is_closure=True, is_voiced=voiced)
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
