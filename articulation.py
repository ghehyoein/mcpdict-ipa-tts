import numpy as np

from certain import VOWELS
from clarity import bounds
from kf_ipa_synth.phonetics import KF26_INDEX

IMPLOSIVES = "ɓɗᶑʄɠʛ"
CLICKS = {
    "ǀ": (4700, 2200),
    "ǂ": (3400, 1550),
    "ǃ": (1700, 1100),
    "ǁ": (2800, 1900),
    "ʘ": (1050, 750),
}
FRICTION = {
    "ʋ": (2300, 1250, 0.105),
    "v": (2900, 1450, 0.15),
    "β": (1700, 1050, 0.14),
    "ʑ": (3950, 1150, 0.18),
    "ʝ": (3100, 900, 0.135),
    "ʒ": (2600, 950, 0.18),
    "z": (5200, 1400, 0.18),
    "f": (4200, 2100, 0.19),
    "x": (1900, 800, 0.17),
}


def motion(tract, events, bank):
    for ev in events:
        a, b = bounds(ev)
        t = tract[a:b]
        p = ev.ipa[0]
        label, _, fric = ev.raw_label.partition(":")
        u = (np.arange(b - a) + 0.5) / (b - a)
        if ev.ipa in ("ʙ", "ʙ̥"):
            shut = bank.raw_lookup_kf26("b", True)[4:6]
            open_lips = bank.raw_lookup_kf26("β")[4:6]
            target = np.where((np.arange(b - a) % 2)[:, None], open_lips, shut)
            t[:, 4:6] += 0.53 * (target - t[:, 4:6])
        elif p == "ʀ":
            shut = bank.raw_lookup_kf26("ɢ", True)
            opened = bank.raw_lookup_kf26("ʁ")
            for j, row in enumerate(t):
                target = shut if j % 2 else opened
                row[8:10] += (0.70 if j % 2 else 0.38) * (target[8:10] - row[8:10])
        elif p in "ɢʁχq":
            t[:, 0] -= 0.1
            t[:, 8] -= 0.08
            t[:, 9] += 0.06
        elif p in IMPLOSIVES:
            if ev.is_closure:
                t[:, 1] -= 0.12 + 0.43 * u
                t[:, 17] -= 0.19 * u
                t[:, 20] -= 0.18
            else:
                t[:, 1] -= 0.24
                t[:, 17] += 0.12
        elif p in "ʮʯɿʅ":
            t[:, 4] += 0.18 if p in "ʮʯ" else -0.04
            t[:, 10] += -0.1 if p in "ʅʯ" else 0.055
            t[:, 11] += 0.055
        if label.startswith("syllable"):
            core = "ʉ" if "ʷ" in label or p in "vʋβ" else "ɨ"
            anchor = bank.raw_lookup_kf26(core)
            t[:, 17:24] += 0.42 * (anchor[17:24] - t[:, 17:24])
            t[:, 3] -= 0.08
            if "ʷ" in label:
                t[:, 4:6] += 0.7 * (anchor[4:6] - t[:, 4:6])
        if label == "͈":
            t[:, 18:21] -= 0.24
            t[:, 17] += 0.12
            if b < len(tract):
                tract[b : b + 2, 18:21] -= 0.10
        if label == "͊":
            t[:, 7] = np.minimum(t[:, 7], -0.25)
        if "̃" in label:
            t[:, 7] = np.maximum(t[:, 7], 0.32)
        if "̻" in label:
            t[:, 10] -= 0.12
            t[:, 12:14] += 0.18
        if "̠" in label:
            t[:, 8] -= 0.13
            t[:, 10] -= 0.15
        if "̈" in label:
            t[:, 8:10] *= 0.62
        if fric:
            aim = bank.raw_lookup_kf26(fric)
            columns = slice(4, 6) if fric in "vʋβf" else slice(8, 14)
            ramp = np.interp(u, [0, 0.3, 0.85, 1], [0.09, 0.32, 0.46, 0.34])
            t[:, columns] += ramp[:, None] * (aim[columns] - t[:, columns])
        if label == "tail" and a:
            pre = tract[max(0, a - 2) : a, 7]
            pre += (0.22 - pre) * np.linspace(0.14, 0.38, len(pre))
        if ("̥" in ev.ipa or "̊" in ev.ipa) and p in "mnŋɲɳɱɴlwɹj":
            t[:, 18:21] += 0.18
        if ev.is_aspiration and ev.is_voiced:
            t[:, 18:21] += 0.10
            t[:, 22] -= 0.06
        np.clip(t, -1, 1, out=t)


def noise(n, centre, width, rng):
    frequencies = np.fft.rfftfreq(n, 1 / 16000)
    weight = np.exp(-0.5 * ((frequencies - centre) / width) ** 2)
    weight *= np.minimum(1, frequencies / 800)
    shaped = np.fft.irfft(np.fft.rfft(rng.standard_normal(n)) * weight, n=n)
    return shaped / (shaped.std() + 1e-8)


def voice_lead(samples, pitches, start, boundary, end):
    stop = min(boundary + 4, end)
    time = np.arange((stop - start) * 320)
    freq = np.interp(time, np.arange(stop - start) * 320 + 160, pitches[start:stop])
    phase = np.cumsum(freq) * (2 * np.pi / 16000)
    cut = (boundary - start) * 320
    anchor = samples[boundary * 320 : stop * 320] * np.hanning(len(phase) - cut)
    pulse = np.zeros(cut)
    for h in range(1, 6):
        harmonic = np.sum(anchor * np.exp(-1j * h * phase[cut:]))
        pulse += np.sqrt(abs(harmonic)) / h * np.cos(h * phase[:cut] + np.angle(harmonic))
    return pulse / (pulse.std() + 1e-8)


def lip_contacts(y, ref, window, voiced, pulse, rng):
    n = len(y)
    beats = max(2, round(n / 480))
    centres = np.array([0.23, 0.74]) if beats == 2 else (np.arange(beats) + 0.5) / beats
    env = np.sqrt(np.convolve(y * y, np.hanning(241) / 120, "same") + 1e-10)
    gain = np.clip(0.54 * ref / env, 0.68, 4)
    y *= 1 + window * (gain - 1)
    position = np.arange(n)
    if voiced:
        opening = np.minimum(1, position / 64) * np.exp(-((position - 100) / 145) ** 2)
        y += opening * ref * np.clip(0.42 - env / ref, 0, 0.36) * pulse
    low = np.convolve(y, np.hanning(33) / 16, "same")
    air = noise(n, 950, 680, rng)
    for j, centre in enumerate(centres * n):
        distance = position - centre
        width = min(171 - 12 * (j % 2), 0.39 * n / beats)
        shut = np.minimum(1, 1.22 * np.cos(np.clip(distance / width, -1, 1) * np.pi / 2) ** 2)
        y += shut * ((0.2 if voiced else 0) * low - 0.96 * y)
        y += window * ref * 0.085 * air * np.exp(-((distance - 0.8 * width) / 55) ** 2)


ONSET_NOISE = {
    "ɸ": (2450, 1820, 0.14),
    "ɬ": (3150, 1350, 0.21),
    "θ": (4800, 2000, 0.085),
    "ç": (3900, 1250, 0.1),
    "χ": (3350, 1240, 0.105),
}


def onset_detail(samples, events, spans, pitches):
    rng = np.random.default_rng(5701)
    index = 0
    for start, end, attack, tail in spans:
        boundary = start + attack
        while index < len(events) and bounds(events[index])[0] < start:
            index += 1
        first = index
        while index < len(events) and bounds(events[index])[0] < boundary:
            index += 1
        onset = events[first:index]
        if not onset or index == len(events) or boundary >= end - tail or events[index].is_sil:
            continue
        phones = [e.ipa for e in onset]
        prefix = len(onset) > 1 and phones[0] in ("h", "ɦ") and phones[1] in (
            "ɾ", "β", "v", "z", "ʐ", "ʑ", "ɕ", "ʂ", "ɦ", "ʙ"
        ) and not onset[0].raw_label
        breath = next((j for j, e in enumerate(onset) if j and (
            (e.is_aspiration and e.is_voiced)
            or (e.ipa == "ɦ" and phones[j - 1] in ("z", "ʑ", "ʒ", "ɸ", "ʈ", "h"))
            or (e.is_aspiration and phones[j - 1] in (
                "ɾ", "ɾ̥", "ʈ", "b", "d", "d̥", "z̥", "z", "ʑ", "v", "ɸ", "θ"
            ))
        )), None)
        lateral = phones == ["l", "d", "d"]
        simple = len(onset) == 1 and not onset[0].raw_label and phones[0] in ("ɦ", "ɲ", "ȵ", "ç", "χ")
        special = any(p in ("ɬ", "ɸ", "θ", "ʙ", "ʙ̥") for p in phones)
        if not (prefix or breath or lateral or simple or special):
            continue
        vowel = samples[boundary * 320 : min(boundary + 6, end - tail) * 320]
        ref = np.clip(vowel.std(), 0.018, 0.13)
        lead = voice_lead(samples, pitches, start, boundary, end - tail)
        for j, e in enumerate(onset):
            a, b = bounds(e)
            y = samples[a * 320 : b * 320]
            pulse = lead[(a - start) * 320 : (b - start) * 320]
            n = len(y)
            u = np.linspace(0, 1, n)
            window = np.sin(np.minimum(1, np.minimum(u, 1 - u) * 6) * np.pi / 2) ** 2
            level = max(y.std(), 1e-6)
            p = e.ipa
            if p in ("ʙ", "ʙ̥"):
                lip_contacts(y, ref, window, e.is_voiced, pulse, rng)
            elif simple and p == "ɦ":
                y += ref * window * (0.16 + 0.28 * u) * pulse
                y += ref * window * 0.11 * noise(n, 1500, 890, rng)
            elif simple and p in ("ɲ", "ȵ"):
                width = 9 if p == "ɲ" else 13
                kernel = np.hanning(width)
                release = y - np.convolve(y, kernel / kernel.sum(), "same")
                y *= 1 - 0.25 * window
                y += release * window * (0.55 + (1.8 if p == "ɲ" else 0.85) * u ** 2)
            elif prefix and j == 0:
                air = noise(n, 1300 if phones[1] in ("β", "v", "ʙ") else 1850, 1080, rng)
                y *= 1 + window * (np.clip(0.14 * ref / level, 0.6, 2.4) - 1)
                y += ref * window * (0.085 + 0.11 * u) * air
                if e.is_voiced:
                    y += ref * window * (0.12 + 0.13 * u) * pulse
            elif j == breath:
                voiced = e.is_voiced
                gain = np.clip((0.15 if voiced else 0.2) * ref / level, 0.34, 2.3)
                y *= 1 + window * (gain - 1)
                y += ref * window * (0.15 - 0.065 * u) * noise(n, 1550, 970, rng)
                if voiced:
                    y += ref * window * (0.16 + 0.27 * u) * pulse
            elif p in ("ɾ", "ɾ̥"):
                distance = np.abs(2 * u - 1)
                open_tip = np.clip((distance - 0.2) * 5, 0, 1)
                if e.is_voiced:
                    y += ref * window * (0.035 + 0.115 * open_tip) * pulse
                y += ref * window * open_tip * (0.05 + 0.08 * u) * noise(n, 2050, 1100, rng)
            elif p in ONSET_NOISE:
                centre, width, strength = ONSET_NOISE[p]
                y += ref * window * strength * (0.65 + 0.6 * u) * noise(n, centre, width, rng)
            elif lateral:
                if p == "l":
                    y *= 1 - 0.31 * window
                elif e.is_closure:
                    y *= 1 - 0.52 * window
            elif e.is_voiced and p in ("b", "d", "β", "v", "ʐ", "ʑ", "ʒ", "z"):
                if e.is_closure:
                    y += ref * window * 0.18 * pulse
                else:
                    y += ref * window * 0.16 * pulse
                    if p in FRICTION:
                        centre, width, strength = FRICTION[p]
                        scale = 0.28 if p == "β" else 0.65
                        y += ref * window * strength * scale * noise(n, centre, width, rng)


def detail(samples, events, spans):
    rng = np.random.default_rng(8153)
    index = 0
    for ev in events:
        a, b = bounds(ev)
        while a >= spans[index][1]:
            index += 1
        start, end, attack, _ = spans[index]
        p = ev.ipa[0]
        label, _, fric = ev.raw_label.partition(":")
        y = samples[a * 320 : b * 320]
        n = len(y)
        u = (np.arange(n) + 0.5) / n
        window = np.sin(np.minimum(1, np.minimum(u, 1 - u) * 6) * np.pi / 2) ** 2
        nearby = samples[max(start, a - 6) * 320 : min(end, b + 8) * 320].reshape(-1, 320)
        ref = np.clip(np.max(nearby.std(axis=1)), 0.025, 0.115)
        level = max(float(y.std()), 1e-6)
        if label == "͈":
            if ev.is_release:
                y *= 1 + window * 0.35
            elif not ev.is_closure:
                y *= 1 + window * 0.23
            if not ev.is_closure:
                start_v = b * 320
                vowel = samples[start_v : min(end * 320, start_v + 640)]
                vowel *= np.linspace(1.24, 1, len(vowel))
        if label == "tail":
            y *= np.interp(u, [0, 0.25, 1], [1, 0.54, 0.24])
        elif label == "lead":
            y *= 1 - 0.38 * window
        if fric:
            centre, width, strength = FRICTION[fric]
            ramp = np.interp(u, [0, 0.22, 0.74, 1], [0.08, 0.6, 1, 0.75])
            y += level * strength * ramp * window * noise(n, centre, width, rng)
        if p == "ʀ":
            env = np.sqrt(np.mean(y.reshape(-1, 320) ** 2, axis=1) + 1e-10)
            gains = np.clip(0.47 * ref / env[::2], 1, 6)
            centres = np.arange(0, b - a, 2) * 320 + 160
            gain = np.interp(np.arange(n), np.r_[0, centres, n - 1], np.r_[1, gains, 1])
            y *= gain
            y += window * noise(n, 1500, 750, rng) * ref * 0.085
            for j in range(480, n, 640):
                y[j - 195 : j + 195] *= 1 - 0.88 * np.minimum(1, np.hanning(390) * 1.42)
        elif p in CLICKS and ev.is_release:
            centre, width = CLICKS[p]
            if "ʷ" in ev.ipa:
                centre *= 0.8
            pulse = noise(n, centre, width, rng)
            x = np.maximum(0, np.arange(n) - 20)
            pulse *= (1 - np.exp(-x / 4)) * np.exp(-x / 65)
            y += pulse * (0.34 / (np.max(abs(pulse)) + 1e-8))
        elif p in IMPLOSIVES:
            if ev.is_closure:
                y *= 1 + window * (np.clip(0.34 * ref / level, 1, 3.5) - 1) * (0.5 + u)
            elif ev.is_release:
                y *= 1 + 0.32 * window
                y += window * np.exp(-4 * u) * ref * 0.29 * noise(n, 1400, 900, rng)
        elif p in "χʁ":
            y += window * ref * (0.18 if p == "χ" else 0.09) * noise(n, 1550, 700, rng)
        elif p in "ɢq" and ev.is_release:
            y += window * ref * 0.28 * noise(n, 1700, 875, rng)
        elif ev.is_aspiration and ev.is_voiced:
            y += window * ref * 0.1 * noise(n, 1700, 1150, rng)
        elif p in "mnŋɲɳɱɴlwɹj" and not ev.is_voiced:
            y += window * ref * 0.086 * noise(n, 1350, 950, rng)
        elif p in "ʮʯɿʅ":
            y += window * level * 0.048 * noise(n, 2950 if p in "ʅʯ" else 4700, 1100, rng)
        if label.startswith("syllable"):
            y *= 1 + window * (np.clip(0.036 / level, 1, 3.5) - 1)
        if (
            start < a < start + attack
            and not (ev.is_closure or ev.is_aspiration or ev.is_release or label)
            and p not in VOWELS + "rɾʀ"
        ):
            gain = np.clip(ref * (0.29 if ev.is_voiced else 0.18) / level, 1, 2.4)
            y *= 1 + window * (gain - 1)


def isolated_i_pose(bank):
    pose = bank.raw_lookup_kf26("i").copy()
    lower = bank.raw_lookup_kf26("ɪ")
    for name in ("HX", "HY", "JX", "JA", "TCX", "TCY", "TTX", "TTY", "TBX", "TBY"):
        j = KF26_INDEX[name]
        pose[j] += 0.60 * (lower[j] - pose[j])
    return pose


def soften_isolated_i(tract, excitation, events, gate, pitches, reference, *, high_single=False):
    for event in events:
        start, end = bounds(event)
        voiced = gate[start:end]
        high = np.clip((np.asarray(pitches[start:end]) - 140) / 82, 0, 1)
        for name, delta in (
            ("HX", 0.15 + 0.18 * high), ("TCX", 0.15), ("TCY", 0.13 + 0.03 * high),
            ("TBY", 0.04 * high), ("TTY", 0.03 * high), ("PR", 0.07 * high),
            ("LD", 0.10), ("LP", -0.07), ("RA", 0.095), ("CA", -0.035),
        ):
            col = tract[start:end, KF26_INDEX[name]]
            np.clip(col + voiced * delta, -1, 1, out=col)
        if high_single:
            mix = reference[start:end]
            for name, delta in (
                ("VO", -0.10), ("VS", 0.18), ("LD", 0.08), ("JA", 0.09),
                ("TTY", -0.065), ("HY", 0.14),
            ):
                col = tract[start:end, KF26_INDEX[name]]
                np.clip(col + mix * delta, -1, 1, out=col)
        attenuation = 0.91 - 0.04 * reference[start:end]
        excitation[..., start * 320 : end * 320] *= np.repeat(1 - attenuation * voiced, 320)


def smooth_isolated_i(samples, events, pitches, gate):
    for event in events:
        a, b = bounds(event)
        y = samples[320 * a : 320 * b]
        t = np.arange(len(y))
        centers = np.arange(b - a) * 320 + 159.5
        phase = np.cumsum(np.interp(t, centers, pitches[a:b])) / 16000
        edge = np.minimum(phase - phase[0], phase[-1] - phase)
        weight = np.clip(edge - 2, 0, 1) * np.interp(t, centers, gate[a:b])
        upper = y - np.convolve(y, np.hanning(11) / 5, "same")
        aligned = sum(np.interp(phase + n, phase, upper) for n in (-2, -1, 1, 2))
        y += weight * (0.25 * aligned - 0.80 * upper)


def balance_isolated_i(y, pitches, *, sustained=False, high=False):
    u = np.linspace(0, 1, len(y))
    centers = 320 * np.arange(len(pitches)) + 159.5
    phase = 2 * np.pi * np.cumsum(np.interp(np.arange(len(y)), centers, pitches)) / 16000
    radius = round(4.1 * 8000 / np.mean(pitches))
    window = np.hanning(2 * radius + 1) / radius

    def harmonic(order):
        carrier = np.exp(1j * order * phase)
        return 2 * carrier * np.convolve(y * carrier.conj(), window, "same")

    high = sustained and high
    h1, h2 = harmonic(1), harmonic(2)
    f0 = np.interp(u, np.linspace(0, 1, len(pitches)), pitches)
    ratio = np.interp(f0, [135, 170, 200, 220, 245, 300], [0.54, 0.48, 0.44, 0.395, 0.34, 0.23])
    ratio *= np.interp(u, [0, 0.33, 0.60, 0.9, 1], [0.91, 0.94, 1.04, 1.23, 1.35])
    if high:
        ratio *= 1.12
    gain = np.clip(ratio * abs(h1) / (abs(h2) + 0.0004), 0.66, 4.2 if high else 3.3)
    body = np.interp(u, [0, 0.13, 0.42, 0.60, 0.84, 1], [0, 0.68, 0.95, 1, 0.94, 0])
    correction = (gain - 1) * h2
    if not high:
        correction = correction - 0.42 * harmonic(3) - 0.44 * harmonic(4)
    x = y + 0.96 * body * correction.real

    def lowpass(hz):
        kernel = np.sinc(hz * np.arange(-54, 55) / 8000) * np.hanning(109)
        return kernel / kernel.sum()

    def level(z):
        return np.sqrt(np.convolve(z * z, np.hanning(641) / 320, "same") + 1e-9)

    amplitude = level(x)

    def resonance(lo, hi, target, limit):
        part = np.convolve(x, lowpass(hi) - lowpass(lo), "same")
        gain = np.clip(target * amplitude / level(part), 0.18, limit)
        return (gain - 1) * part

    strength = np.interp(u, [0, 0.08, 0.22, 0.65, 0.84, 1], [0, 0.68, 0.95, 1, 0.88, 0])
    if sustained:
        focus = np.interp(u, [0, 0.21, 0.52, 0.8, 1], [0.70, 0.90, 1.0, 1.08, 0.72])
        if high:
            weight = np.clip((f0 - 171) / 53, 0, 1)
            focus *= 1 - weight * np.interp(
                u, [0, 0.18, 0.39, 0.62, 0.8, 1], [0.07, 0.30, 0.26, 0.16, 0.05, 0.03]
            )
            x += strength * (
                resonance(850, 1830, 0.019, 1.3) + resonance(1830, 2240, 0.043, 3.8)
                + resonance(2240, 2660, 0.034 * focus, 3.3)
                + resonance(2660, 2950, 0.025 * focus, 3.5)
                + resonance(2950, 3340, 0.102 * focus, 5.6)
                + resonance(3340, 3950, 0.132 * focus, 10)
            )
        else:
            x += strength * (
                resonance(850, 1850, 0.010, 1.0) + resonance(1850, 2350, 0.017, 1.0)
                + resonance(2350, 2700, 0.048 * focus, 3.3)
                + resonance(2700, 2900, 0.046 * focus, 3.5)
                + resonance(2900, 3320, 0.088 * focus, 4.2)
                + resonance(3320, 3930, 0.096 * focus, 9)
            )
    else:
        x += strength * (
            resonance(850, 1850, 0.010, 1.0) + resonance(1850, 2350, 0.024, 1.15)
            + resonance(2330, 2720, 0.061, 2.8) + resonance(2720, 3280, 0.091, 2.6)
            + resonance(3280, 3930, 0.091, 6.8)
        )
    envelope = np.interp(
        u, [0, 0.11, 0.2, 0.34, 0.47, 0.61, 0.75, 0.85, 0.93, 1],
        [0.41, 0.62, 0.71, 0.90, 1.12, 1.38, 1.45, 0.89, 0.51, 0.42],
    )
    x *= 1 + 0.82 * (envelope - 1)
    if high:
        carrier = h1 * np.exp(-1j * phase)
        kernel = np.hanning(6 * radius + 1)
        mean = np.convolve(carrier, kernel / kernel.sum(), "same")
        drift = np.angle(carrier * mean.conj()) * 16000 / (2 * np.pi * f0)
        ripple = (abs(carrier) - abs(mean)) / (abs(mean) + 0.0005)
        weight *= np.interp(u, [0, 0.13, 0.26, 0.52, 0.77, 0.9, 1], [0, 0.6, 1, 0.76, 1, 0.5, 0])
        t = np.arange(len(x))
        x = np.interp(t + weight * np.clip(1.8 * drift, -0.95, 0.95), t, x)
        x *= 1 + weight * np.clip(1.2 * ripple, -0.055, 0.055)
    return x


def ease_glottal_onsets(tract, events, spans, gate):
    starts = {a: b for a, b, _, _ in spans}
    regions = []
    for stop, following in zip(events, events[1:]):
        if not stop.is_closure or not stop.ipa.startswith("ʔ") or following.is_sil:
            continue
        a, b = bounds(stop)
        if a not in starts or b >= starts[a]:
            continue
        release = 0
        if gate[b]:
            voice = tract[a:b, 18:24]
            opening = np.linspace(0.24, 0.50, b - a)
            voice += opening[:, None] * (tract[b, 18:24] - voice)
            pressure = tract[a:b, KF26_INDEX["PR"]]
            np.maximum(-1, pressure - 0.18, out=pressure)
            release = min(560, 320 * (bounds(following)[1] - b))
        regions.append((320 * a, 320 * b, release))
    return regions


def balance_glottal_onsets(samples, regions):
    for start, boundary, release in regions:
        y = samples[start : boundary + release]
        width = boundary - start
        t = np.arange(len(y))
        u = np.clip((t - width + 160) / (160 + release), 0, 1)
        weight = np.cos(u * np.pi / 2) ** 2
        if start:
            weight *= np.sin(np.minimum(1, t / (width * 0.55)) * np.pi / 2) ** 2
        y *= 1 - (0.39 if start else 0.91) * weight


def palatal_onset(tract, start, boundary):
    strength = np.r_[np.linspace(0.78, 1.14, boundary - start), 1.46, 1.05, 0.35]
    for name, delta in (
        ("TTX", -0.089), ("TTY", 0.03), ("TBY", 0.055), ("TCY", 0.075),
        ("LP", 0.075), ("PS", -0.16), ("PR", -0.10),
    ):
        col = tract[start : boundary + 3, KF26_INDEX[name]]
        np.clip(col + strength * delta, -1, 1, out=col)


def balance_palatal_onset(samples, start, boundary):
    y = samples[start * 320 : (boundary + 3) * 320]
    db = np.interp(np.arange(len(y)), [0, len(y) - 1440, len(y) - 480, len(y) - 1],
                   [-6.5, -6.5, -3, 0])
    y *= 10 ** (db / 20)


def ease_high_i(tract, events, pitches, gate, reference):
    regions = []
    for event in events:
        if event.ipa != "i" or event.raw_label != "plain_i":
            continue
        a, b = bounds(event)
        u = np.clip((np.asarray(pitches[a:b]) - 188) / 26, 0, 1)
        strength = u * u * (3 - 2 * u) * gate[a:b]
        if not strength.any():
            continue
        if a:
            strength *= np.minimum(1, np.arange(b - a) / 2)
        if b < len(tract):
            strength *= np.minimum(1, np.arange(b - a)[::-1] / 2)
        correction = strength * (1 - reference[a:b])
        for name, shift in (
            ("JA", -0.06), ("TTY", -0.045), ("TBY", -0.045), ("TCY", -0.022),
            ("PR", -0.045), ("CA", 0.015), ("XB", np.linspace(0.04, 0, b - a)),
        ):
            col = tract[a:b, KF26_INDEX[name]]
            np.clip(col + correction * shift, -1, 1, out=col)
        regions.append((a, b, strength * (1 - 0.85 * reference[a:b])))
    return regions


def reduce_i_hiss(samples, regions):
    if not regions:
        return
    cutoff = 3600 / 8000
    kernel = np.sinc(cutoff * np.arange(-18, 19)) * np.hanning(37)
    kernel /= kernel.sum()
    for a, b, strength in regions:
        y = samples[a * 320 : b * 320]
        weight = np.interp(np.arange(len(y)), np.arange(b - a) * 320 + 159.5, strength)
        y += 0.72 * weight * (np.convolve(y, kernel, "same") - y)


def relax_i(tract, start, end, pitches, gate):
    frames = np.arange(start, end)
    weight = np.interp(pitches[start:end], [140, 176, 222, 250], [0.42, 0.64, 1.0, 1.06])
    if start:
        weight *= np.minimum(1, (frames - start + 1) / 2.6)
    if end < len(tract):
        weight *= np.minimum(1, (end - frames) / 2.6)
    weight *= gate[start:end]
    for key, amount in (("TTY", 0.055), ("TBY", 0.065), ("TCY", 0.018), ("XB", 0.065), ("CA", 0.035)):
        column = tract[start:end, KF26_INDEX[key]]
        np.maximum(-1, column - amount * weight, out=column)


def close_oral_i(tract, events, opening, pitches=None, gate=None):
    def nasal(event):
        return event.ipa.startswith(tuple("mnŋɲɳɱɴȵ")) or "̃" in event.ipa + event.raw_label

    for index, event in enumerate(events):
        if event.ipa != "i" or event.raw_label not in ("", "plain_i"):
            continue
        start, end = bounds(event)
        if event.raw_label == "plain_i" and pitches is not None and gate is not None:
            relax_i(tract, start, end, pitches, gate)
        onset = index > 0 and nasal(events[index - 1])
        coda = index + 1 < len(events) and nasal(events[index + 1])
        for frame in range(start, end):
            weight = min(3, frame - start + 1 if onset else 3, end - frame if coda else 3) / 3
            current = tract[frame, opening]
            if current > -0.90:
                tract[frame, opening] = current + weight * (-0.90 - current)
