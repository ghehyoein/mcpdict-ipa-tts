import argparse
import json
import re
import sys
import unicodedata
import warnings
import wave
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from approximation import bare_ipa
from articulation import (
    balance_glottal_onsets,
    balance_isolated_i,
    balance_palatal_onset,
    close_oral_i,
    detail,
    ease_glottal_onsets,
    ease_high_i,
    isolated_i_pose,
    motion,
    onset_detail,
    palatal_onset,
    reduce_i_hiss,
    smooth_isolated_i,
    soften_isolated_i,
)
from certain import prepare
from clarity import (
    bounds,
    contacts,
    ease_h,
    modal_mask,
    periodic_smooth,
    retraction,
    source,
    tip_motion,
)
from kf_ipa_synth.baseline import build_condition_from_segments, kf26_and_f0_to_m27
from kf_ipa_synth.m27_contract import normalize_f0_m27
from kf_ipa_synth.phonetics import KF26_INDEX, PHON_FEAT_NAMES_32, SegmentEvent
from kf_ipa_synth.pose_bank import PoseBank
from modifiers import ALIASES, register
from prosody import (
    BASE_HZ,
    GAP_FRAMES,
    creak_envelope,
    creak_windows,
    finish,
    schedule,
    select_tones,
    shape,
    word_forms,
)

M = ROOT / "models"
VOICES = ("light",)


def session(path):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def norm(s):
    return unicodedata.normalize("NFD", s)


def silence():
    return np.zeros(GAP_FRAMES * 320, dtype=np.float32)


def join_clips(clips):
    parts = []
    pause = np.zeros(1920, dtype=np.float32)
    heard = False
    for clip in clips:
        if clip.any():
            if heard:
                parts.append(pause)
            heard = True
        parts.append(clip)
    if not parts:
        return silence()
    return parts[0] if len(parts) == 1 else np.concatenate(parts)


def use_m33(text, hz):
    return hz == BASE_HZ and re.fullmatch(r"i[1-6]{0,3}", text) is not None


def single_i(text, f0):
    key = text[:2] if len(set(text[1:])) == 1 else text
    if sys.platform == "emscripten":
        data = (M / "m33" / key).read_bytes()
        return np.frombuffer(data, dtype="<i2").astype("f4") / 32767
    from m33_i import synth
    from kf_ipa_synth.m27_contract import denormalize_f0_m27

    return synth(denormalize_f0_m27(f0))


def isolated_i_offset(target, neutral):
    if 12 * np.log2(target.max() / target.min()) > 1:
        return 0.2 * (12 * np.log2(neutral / BASE_HZ) - 0.28)
    return np.interp(
        np.linspace(0, 1, len(target)),
        [0, 0.10, 0.20, 0.32, 0.43, 0.55, 0.70, 0.81, 0.92, 1],
        [-1.96, -0.65, -0.17, -0.12, 0.34, 0.20, -0.42, -0.18, -0.56, -2.10],
    )


def isolated_i_reference(pitches, spans, gate):
    guide = np.asarray(pitches, dtype=float).copy()
    weight = np.zeros_like(gate)
    for start, end in spans:
        target = guide[start:end]
        mix = np.clip((target.max() - 188) / 8, 0, 1)
        if not mix:
            continue
        neutral = shape(end - start, BASE_HZ, None, 0, 0, 0, 1)
        strength = mix * mix * (3 - 2 * mix) * gate[start:end]
        offset = isolated_i_offset(target, neutral)
        pitches[start:end] = np.clip(target * 2 ** (strength * offset / 12), 60, 500)
        target[:] = (1 - strength) * target + strength * neutral
        weight[start:end] = strength
    return guide, weight


def taper_isolated_i(samples, high, neutral, reference, pitches, sustained):
    for a, b in high + neutral:
        y = samples[a * 320 : b * 320]
        u = np.linspace(0, 1, len(y))
        untoned = (a, b) in neutral
        mix = np.ones_like(u) if untoned else np.interp(u, np.linspace(0, 1, b - a), reference[a:b])
        if a:
            mix *= np.minimum(1, u * 10)
        if b < len(reference):
            mix *= np.minimum(1, (1 - u) * 10)
        if not untoned:
            gain = np.interp(u, [0, 0.10, 0.31, 0.5, 0.7, 0.9, 1], [0.9, 1, 1, 0.94, 0.8, 0.73, 0.72])
            y *= 1 + mix * (gain - 1)
        if untoned or reference[a:b].all():
            balanced = balance_isolated_i(
                y, pitches[a:b], sustained=sustained, high=sustained and not untoned
            )
            y += mix * (balanced - y)
            if sustained:
                levels = (
                    [0.83, 0.90, 1, 1.05, 1.03, 1, 0.91, 0.80, 0.83, 0.90] if untoned else
                    [0.50, 0.59, 0.78, 0.92, 1.12, 1.20, 1.23, 1.12, 1.01, 0.82]
                )
                y *= np.interp(u, [0, 0.11, 0.22, 0.33, 0.45, 0.59, 0.70, 0.82, 0.92, 1], levels)


class Reader:
    def __init__(self, *, voice="light"):
        if voice not in VOICES:
            raise ValueError(voice)
        self.voice = voice
        self.m33_available = True
        self.bank = PoseBank(
            M / "canonical_ipa_poses_narrow.json", M / "jd2_starter_fallback_poses.json"
        )
        self.cfg = json.loads((M / "profile.json").read_text("utf8"))
        self.keys = {
            norm(k): k for k in [*self.bank.fallback_poses, *self.bank.poses] if k != "sil"
        }
        for k in self.cfg["derived"]:
            self.keys[norm(k)] = k
        self.keys.update({norm(k): v for k, v in self.cfg["aliases"].items()})
        for k in ["ŋ̍", "ŋ̩", "t͡ʃʰ", "ᴇ", "ɿ"]:
            self.keys[norm(k)] = k
        self.keys["ŋ̩"] = "ŋ̍"
        for base in ("l", "m", "n", "ɲ"):
            for mark in ("̍", "̩"):
                self.keys[norm(base + mark)] = base + "̩"
        self.gestures = json.loads((M / "gestures.json").read_text("utf8"))
        self.keys.update({key: key for key in self.gestures})
        self.history = json.loads((M / "history.json").read_text("utf8"))
        for key, action in self.history.items():
            if key in self.keys:
                raise ValueError(f"重复动作 {key}")
            self.keys[key] = key
            if "blend" in action:
                self.cfg["blend"][key] = action["blend"]
        for k in ("tʂ", "tʂʰ", "dʐ", "dʐʰ", "dʐʱ"):
            self.keys[k] = k
        self.keys["A"] = "A"
        self.extra = register(self)
        self.initial = {}
        for key in self.keys:
            self.initial.setdefault(key[0], []).append(key)
        self.tract = session(M / "ipa2tract_lite.onnx")
        self.vox = session(M / "tract2vox_lite.onnx")
        self.speaker = np.zeros(512, dtype=np.float32)

    def parse(self, s):
        s = norm(s.translate(ALIASES))
        s = re.sub(r"([̥̃])\1+", r"\1", s)
        paths = {len(s): []}
        for i in range(len(s) - 1, -1, -1):
            candidates = [
                k for k in self.initial.get(s[i], ()) if s.startswith(k, i) and i + len(k) in paths
            ]
            if candidates:
                k = max(candidates, key=len)
                paths[i] = [self.keys[k], *paths[i + len(k)]]
        if 0 not in paths:
            raise ValueError(f"未支持的音节或标记 {s!r}")
        return paths[0]

    def segments(self, segment):
        if " " in segment:
            phones, lengths = [], {}
            for syllable in segment.split(" "):
                chunk, timing = self.segments(syllable)
                lengths.update({len(phones) + k: v for k, v in timing.items()})
                phones.extend(chunk)
            return phones, lengths
        if not segment:
            raise ValueError("缺少音段")
        parts = re.split(r"([ːˑ])", segment)
        phones = []
        lengths = {}
        for part in parts:
            if part in ("ː", "ˑ"):
                if not phones or len(phones) - 1 in lengths:
                    raise ValueError("长度符号位置不正确")
                lengths[len(phones) - 1] = 2 if part == "ː" else 1.5
            elif part:
                try:
                    phones.extend(self.parse(part))
                except ValueError:
                    plain = bare_ipa(part)
                    if not plain or plain == part:
                        raise
                    phones.extend(self.parse(plain))
        if any(k in ("ʰ", "ʱ") and i for i, k in enumerate(phones)):
            raise ValueError("送气附标位置不明")
        if all(self.extra.get(k, {}).get("reduced") for k in phones):
            raise ValueError("上标缺少音段")
        if phones == ["ŋ"]:
            phones = ["ŋ̍"]
        return phones, lengths

    def synth(self, text, hz=BASE_HZ, *, sandhi=False, separate=True):
        if not (0 < len(text) <= 400 and 60 <= hz <= 500):
            raise ValueError("请输入 1–400 个字符，基频范围 60–500 Hz")
        clips = []
        cache = {}
        for form in word_forms(text):
            value = prepare(select_tones(form, sandhi))
            for unit in value.split() if separate else [value]:
                if not unit:
                    continue
                if unit not in cache:
                    cache[unit] = self._synth(unit, hz)
                clips.append(cache[unit])
        return join_clips(clips)

    def _synth(self, text, hz):
        events = []
        pitches = []
        envelopes = []

        def add(ipa, n, **kwargs):
            start = len(pitches)
            events.append(SegmentEvent(start / 50, (start + n) / 50, ipa, **kwargs))
            pitches.extend([hz] * n)

        def add_nasal(n):
            envelopes.append((len(pitches) * 320, n * 320))

        spans = []
        isolated_i = set()
        high_isolated_i = []
        neutral_i = []
        checked_i = []
        after_initial = []
        palatal_i = []
        interruptions = []
        sustained = bool(re.fullmatch(r"i(?:[1-6]*[456][1-6]*)?", text))
        tokens = text.split()
        for pos, syll in enumerate(tokens):
            m = re.fullmatch(r"(.+?)([0-6]+)?", syll)
            phones, lengths = self.segments(m[1])
            start = len(pitches)
            attack, tail = schedule(
                self, phones, lengths, add, add_nasal, len(tokens) > 1,
                vowel_frames=15 if sustained else 12,
            )
            n = len(pitches) - start
            contour = shape(n, hz, m[2], attack, tail, pos, len(tokens))
            if len(phones) == 1 and events[-1].raw_label == "plain_i":
                isolated_i.add(events[-1])
                if not m[2]:
                    neutral_i.append((start, len(pitches)))
                    offset = np.interp(
                        np.linspace(0, 1, n), [0, 0.12, 0.30, 0.55, 0.75, 1],
                        [-2.35, -1.94, -1.05, 0.27, 0.81, 0.52],
                    )
                    if sustained:
                        offset += np.interp(
                            np.linspace(0, 1, n), [0, 0.16, 0.35, 0.50, 0.69, 0.82, 1],
                            [0, 0.06, -0.27, 0.28, -0.28, 0.12, 0],
                        )
                    contour = np.clip(contour * 2 ** (offset / 12), 60, 500)
                elif any(d in "456" for d in m[2]):
                    high_isolated_i.append((start, len(pitches)))
            if (
                phones[-2:] == ["i", "ʔ"] and events[-2].raw_label == "plain_i"
                and m[2] and "0" not in m[2] and any(d in "456" for d in m[2])
                and contour.max() > 188
                and start + attack == bounds(events[-2])[0]
            ):
                stop = start + n - tail
                checked_i.append((start + attack, stop, start + n))
                if not attack:
                    high_isolated_i.append((start, stop))
                    isolated_i.add(events[-2])
                else:
                    after_initial.append((start + attack, stop))
            if phones == ["ɕ", "i"] and not lengths:
                palatal_i.append((start, start + attack))
            pitches[start:] = contour
            spans.append((start, start + n, attack, tail))
            interruptions.extend(creak_windows(m[2], start + attack, start + n - tail))
        frames = len(pitches)
        if not frames:
            raise ValueError("IPA 为空")

        if all(e.is_sil for e in events):
            return np.zeros(frames * 320, dtype=np.float32)

        def lookup(ev):
            if ev in isolated_i:
                return isolated_i_pose(self.bank)
            offset = self.history.get(ev.ipa, {}).get("offset")
            if offset:
                base, marked, plain = map(self.bank.raw_lookup_kf26, offset)
                return base + (marked - plain)
            blend = self.cfg["blend"].get(ev.ipa)
            if blend:
                a, b, w = blend
                return (1 - w) * self.bank.raw_lookup_kf26(a) + w * self.bank.raw_lookup_kf26(b)
            return self.bank.raw_lookup_kf26(ev.ipa, ev.is_closure)

        def mask(ev, weights):
            if ev.ipa == "ʔ̙":
                weights = weights.copy()
                weights[[0, 1, 8, 9]] = 0.8
            return weights

        gate = modal_mask(events, frames)
        creaky = [slice(round(c - r), round(c + r)) for c, r in interruptions]
        for region in creaky:
            gate[region] = 0
        guide, reference = isolated_i_reference(pitches, high_isolated_i, gate)
        if sustained and high_isolated_i and len(set(text[1:])) == 1:
            drift = np.interp(
                np.linspace(0, 1, frames), [0, 0.2, 0.36, 0.55, 0.69, 0.82, 1],
                [0, 0, 0.12, -0.072, -0.12, 0, 0],
            )
            pitches[:] = np.clip(pitches * 2 ** (drift * reference / 12), 60, 500)
        for a, b in after_initial:
            target = guide[a:b]
            neutral = shape(b - a, BASE_HZ, None, 0, 0, 0, 1)
            offset = isolated_i_offset(target, neutral) * np.minimum(1, np.arange(b - a) / 2)
            pitches[a:b] = np.clip(target * 2 ** (offset / 12), 60, 500)
        f0 = normalize_f0_m27(np.asarray(pitches, "f4"))
        if self.m33_available and use_m33(text, hz):
            try:
                return single_i(text, f0)
            except OSError as error:
                self.m33_available = False
                warnings.warn(f"M33 unavailable, using M27 for isolated i: {error}", RuntimeWarning)
        tract_f0 = normalize_f0_m27(guide) if high_isolated_i else f0
        cond, base, *_ = build_condition_from_segments(
            events, frames, tract_f0, lookup, phon_dim=32, mask_override=mask
        )
        if creaky:
            features = cond[:, -len(PHON_FEAT_NAMES_32) - 1 : -1]
            for region in creaky:
                features[region, PHON_FEAT_NAMES_32.index("phonation_creaky")] = 1
                features[region, PHON_FEAT_NAMES_32.index("phonation_breathy")] = 0
        tract = self.tract.run(
            ["x_hat"],
            {"cond": cond[None], "x_base": base[None], "alpha": np.ones(1, "f4")},
        )[0][0]
        source(tract, gate)
        retraction(tract, events, spans)
        tip_motion(tract, events, self.bank)
        motion(tract, events, self.bank)
        close_oral_i(tract, events, KF26_INDEX["VO"], guide, gate)
        glottal = ease_glottal_onsets(tract, events, spans, gate)
        rng = np.random.default_rng(20261122)
        envelope = rng.standard_normal((1, 2, frames * 2)).astype("f4")
        excitation = rng.standard_normal((1, 1, frames * 320)).astype("f4")
        soften_isolated_i(
            tract, excitation, isolated_i, gate, guide, reference,
            high_single=sustained and bool(high_isolated_i),
        )
        high_i = ease_high_i(tract, events, pitches, gate, reference)
        for start, boundary in palatal_i:
            palatal_onset(tract, start, boundary)
        samples = self.vox.run(
            None,
            {
                "m27_norm": kf26_and_f0_to_m27(tract, f0)[None],
                "spk_seq": np.broadcast_to(self.speaker, (1, frames, 512)).copy(),
                "env_rand": envelope,
                "n_wb": excitation,
            },
        )[0].ravel()
        periodic_smooth(samples, pitches, gate)
        reduce_i_hiss(samples, high_i)
        smooth_isolated_i(samples, isolated_i, pitches, gate)
        for start, boundary in palatal_i:
            balance_palatal_onset(samples, start, boundary)
        contacts(samples, events)
        ease_h(samples, events)
        detail(samples, events, spans)
        onset_detail(samples, events, spans, pitches)
        for offset, length in envelopes:
            curve = self.cfg["nasal_db"]
            samples[offset : offset + length] *= 10 ** (
                np.interp(np.linspace(0, 1, length), np.linspace(0, 1, len(curve)), curve) / 20
            )
        finish(samples, spans)
        balance_glottal_onsets(samples, glottal)
        for a, b in after_initial:
            reference[a:b] = np.minimum(1, (np.arange(b - a) + 0.1) / 2.0)
        taper_isolated_i(samples, high_isolated_i + after_initial, neutral_i, reference, pitches, sustained)
        for a, b, end in checked_i:
            vowel = samples[a * 320 : b * 320]
            u = np.linspace(0, 1, len(vowel))
            vowel *= np.interp(
                u, [0, 0.19, 0.49, 0.77, 0.9, 0.97, 1],
                [1, 1, 1.08, 1.31, 1.84, 1.46, 0.6],
            )
            closure = samples[b * 320 : end * 320]
            closure *= 0.6 * np.maximum(0, 1 - np.arange(len(closure)) / 260) ** 2
        for center, radius in interruptions:
            creak_envelope(samples, center, radius)
        for ev in events:
            if not ev.is_sil:
                continue
            a, b = round(ev.start_sec * 16000), round(ev.end_sec * 16000)
            samples[a:b] = 0
            fade = min(64, a)
            if fade:
                samples[a - fade : a] *= np.linspace(1, 0, fade)
            fade = min(64, len(samples) - b)
            if fade:
                samples[b : b + fade] *= np.linspace(0, 1, fade)
        peak = float(np.max(np.abs(samples)))
        if peak > 0.98:
            samples *= 0.98 / peak
        if samples.size != 320 * frames or not np.isfinite(samples).all() or samples.std() < 1e-5:
            raise ValueError("音频输出无效")
        return samples


def citation(raw):
    tones = json.loads((M / "shengxian-tones.json").read_text("utf8"))
    match = re.fullmatch(r"([^0-9\s]+)([1-8])[-=]?", raw)
    if not match:
        raise ValueError(f"嵊縣字表格式无效 {raw!r}")
    return match[1] + tones[match[2]][0]


def save(path, x):
    with wave.open(str(path), "wb") as w:
        w.setparams((1, 2, 16000, 0, "NONE", ""))
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("ipa")
    p.add_argument("wav")
    p.add_argument("--hz", type=float, default=BASE_HZ)
    p.add_argument("--sandhi", action="store_true")
    p.add_argument("--shengxian-table", action="store_true", help="嵊縣字表单字调类模式")
    p.add_argument("--voice", choices=VOICES, default="light")
    args = p.parse_args()
    save(
        args.wav,
        Reader(voice=args.voice).synth(
            " ".join(citation(x) for x in args.ipa.split()) if args.shengxian_table else args.ipa,
            args.hz,
            sandhi=args.sandhi,
        ),
    )
