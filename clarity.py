import numpy as np

from certain import VOWELS
from kf_ipa_synth.phonetics import KF26_INDEX


def bounds(event):
    return round(event.start_sec * 50), round(event.end_sec * 50)


def modal_mask(events, n):
    gate = np.zeros(n, dtype="f4")
    for e in events:
        if not e.is_voiced or e.is_closure or e.is_aspiration or any(c in e.ipa for c in "̤̰ʱ"):
            continue
        if e.ipa[0] in "ʅʯʮɿ" or e.ipa[0] not in VOWELS + "lmŋnɲȵɴɱɳwjɥɰ":
            continue
        i, j = bounds(e)
        gate[i:j] = 1
    return gate


def source(tract, gate):
    tract[:, 18:20] = np.minimum(1.0, tract[:, 18:20] + gate[:, None] * [0.015, 0.04])
    tract[:, 24:26] -= (tract[:, 24:26] + 1) * (0.22 * gate[:, None])
    if gate.any():
        active = gate > 0
        ramp = gate * (0.5 + 0.25 * (np.r_[0, gate[:-1]] + np.r_[gate[1:], 0]))
        for name, delta in (("XB", 0.20), ("CA", 0.10), ("RA", 0.25)):
            i = KF26_INDEX[name]
            tract[active, i] = np.clip(tract[active, i] + ramp[active] * delta, -1, 1)


def periodic_smooth(x, pitches, gate):
    if not gate.any():
        return
    t = np.arange(len(x))
    f = np.interp(t, np.arange(len(pitches)) * 320 + 159.5, pitches)
    phase = np.cumsum(f) / 16000

    def power(y, half=160):
        total = np.cumsum(np.r_[0.0, y * y], dtype=float)
        return (total[np.minimum(len(y), t + half)] - total[np.maximum(0, t - half)]) / (2 * half)

    mask = np.repeat(gate, 320)
    edge = np.flatnonzero(np.diff(np.r_[0, mask, 0]))
    weight = np.zeros(len(x))
    for i, j in edge.reshape(-1, 2):
        p = phase[i:j]
        distance = np.minimum(p - p[0], p[-1] - p)
        weight[i:j] = np.sin(np.clip(distance - 2, 0, 1) * np.pi / 2) ** 2
    kernel = np.hanning(11) / 5
    low = np.convolve(x, kernel, "same")
    before = np.interp(phase - 1, phase, low)
    after = np.interp(phase + 1, phase, low)
    energy = power(low)
    similarity = 1 - (power(before - low) + power(after - low)) / (
        2 * energy + power(before) + power(after) + 1e-10
    )
    weight *= np.clip((similarity - 0.48) / 0.36, 0, 1)
    near = np.interp(phase - 1, phase, x) + np.interp(phase + 1, phase, x)
    far = np.interp(phase - 2, phase, x) + np.interp(phase + 2, phase, x)
    excess = np.clip((power(x - low) / (power(x) + 1e-10) - 0.14) / 0.47, 0, 1)
    y = x + (0.36 + 0.36 * excess) * (0.34 * near + 0.16 * far - x)
    y += (0.07 + 0.18 * excess) * (np.convolve(y, kernel, "same") - y)
    gain = np.clip(((power(y, 400) + 1e-6) / (power(y, 120) + 1e-6)) ** 0.16, 0.88, 1.12)
    gain *= np.clip(((power(x, 320) + 1e-6) / (power(y, 320) + 1e-6)) ** 0.46, 1, 1.68)
    x += weight * (y * gain - x)


def retraction(tract, events, spans):
    starts = {start for start, *_ in spans}
    columns = [KF26_INDEX[k] for k in ("HX", "HY", "JA", "LD", "TCX", "TCY")]
    pending = None
    for ev in events:
        a, b = bounds(ev)
        if a in starts or "̘" in ev.ipa:
            pending = None
        if ev.ipa[0] not in VOWELS:
            if "ˤ" in ev.ipa:
                pending = "ˤ"
            elif "̙" in ev.ipa and pending is None:
                pending = "̙"
            continue
        onset, pending = pending, None
        if ev.ipa[0] in "ʅʯʮɿ" or "̘" in ev.ipa:
            continue
        direct = "ˤ" if "ˤ" in ev.ipa else "̙" if "̙" in ev.ipa else None
        if not (direct or onset):
            continue
        t = (np.arange(b - a) + 0.5) / (b - a)
        shift = np.zeros((b - a, len(columns)))
        if direct:
            hold = 0.8 + 0.2 * np.sin(np.pi * t)
            if direct == "̙":
                hold *= 0.7
            shift += hold[:, None] * [-0.10, 0.09, -0.035, 0, -0.09, -0.08]
        if onset and onset != direct:
            if onset == "ˤ":
                delta = [-0.26, 0.18, -0.08, 0, -0.23, -0.19]
            else:
                delta = [-0.19, 0.14, -0.055, 0, -0.15, -0.14]
            spread = np.interp(t, [0, 0.24, 0.62, 0.88, 1], [1, 1, 0.76, 0.27, 0])
            if direct:
                spread *= 0.55
            shift += spread[:, None] * delta
        if ev.ipa[0] in "ouɔʊ":
            shift[:, 1] *= 1.65
            shift[:, 3] = -0.28 * shift[:, 0]
            shift[:, 4] *= 0.85
            shift[:, 5] *= 2.15
        elif ev.ipa[0] in "aɑ":
            shift[:, 1] *= 1.3
            shift[:, 4] *= 0.8
        tract[a:b, columns] = np.clip(tract[a:b, columns] + shift, -1, 1)


def tip_motion(tract, events, bank):
    seal = bank.raw_lookup_kf26("d", True)[10:14]
    open_tip = bank.raw_lookup_kf26("r")[10:14]
    for ev in events:
        if not ev.ipa.startswith(("r", "ɾ")):
            continue
        tap = ev.ipa.startswith("ɾ")
        start, end = bounds(ev)
        closing, opening = (0.50, 0.30) if tap else (0.92, 0.48)
        for i in range(start, end):
            closed = abs(2 * i + 1 - start - end) <= 1 if tap else (i - start) % 2
            target = seal if closed else open_tip
            strength = closing if closed else opening
            tract[i, 10:14] += strength * (target - tract[i, 10:14])


def contacts(x, events):
    kernel = np.hanning(37)
    kernel /= kernel.sum()
    for ev in events:
        if not ev.ipa.startswith(("r", "ɾ")):
            continue
        tap = ev.ipa.startswith("ɾ")
        a, b = bounds(ev)
        y = x[a * 320 : b * 320]
        frame_rms = np.sqrt(np.mean(y.reshape(-1, 320) ** 2, axis=1) + 1e-10)
        context = x[max(0, a - 6) * 320 : (b + 7) * 320].reshape(-1, 320)
        reference = np.max(np.sqrt(np.mean(context**2, axis=1)))
        target = reference * (0.47 if ev.is_voiced else 0.25)
        opened = np.array([0, b - a - 1]) if tap else np.arange(0, b - a, 2)
        gains = np.clip(target / frame_rms[opened], 1, 6 if tap else 3.8)
        centres = opened * 320 + 160
        envelope = np.interp(np.arange(len(y)), np.r_[0, centres, len(y) - 1], np.r_[1, gains, 1])
        y *= np.convolve(np.pad(envelope, 80, mode="edge"), np.hanning(161) / 80, "valid")
        closures = [(a + b) * 160] if tap else range(a * 320 + 480, b * 320, 640)
        for centre in closures:
            width = 196
            clip = x[centre - width : centre + width]
            shut = np.minimum(1, np.hanning(2 * width) * 1.38)
            if ev.is_voiced:
                low = np.convolve(clip, kernel, mode="same")
                clip += shut * (0.18 * low - 0.97 * clip)
            else:
                clip *= 1 - 0.99 * shut


def ease_h(x, events):
    for i in range(1, len(events) - 1):
        e = events[i]
        if (
            e.ipa == "h"
            and not e.is_aspiration
            and events[i - 1].ipa[0] in VOWELS
            and events[i + 1].ipa[0] in VOWELS
        ):
            a, b = bounds(e)
            y = x[320 * a : 320 * b]
            y *= 10 ** (-5 * np.minimum(1.0, 4 * np.hanning(len(y))) / 20)
