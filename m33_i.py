import hashlib
import os
import tempfile
import urllib.request
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort

REVISION = "c9488a3e933343b6c50f2e0bcd84d7b68387d231"
ORIGIN = f"https://raw.githubusercontent.com/Nephelium/VoxFigura/{REVISION}/assets/web-synthesis"
MODELS = {
    "IPA2Tract-Lite": "f0f663ae9272b51cb12429336408b5e157a6565774448934469ddde81f5f6130",
    "Tract2Vox-Lite": "1e45414aaa0257c67750fb653ffc89959eb7fcb528d9430f73d9bc17713cb934",
}
POSE = (
    0.6934, -0.1255, 0.5352, 0.0283, -0.0464, 0.0166, 0.1248, -0.975,
    0.5508, 0.1699, 0.0106, -0.2461, 0.3945, -0.0312, -0.5391, -0.8906,
    0.1348, 0.1279, 0.6484, 0.0236, 0.0447, -0.4512, -0.4414, 0.0605,
    -0.1924, 0.9062, -0.8164, -0.9766, 0.3789, -0.9258, -0.9414, -0.0138, -0.9609,
)


@lru_cache(maxsize=2)
def session(name):
    cache = Path(os.environ.get("IPA_TTS_CACHE") or Path.home() / ".cache" / "mcpdict-ipa-tts")
    digest = MODELS[name]
    path = cache / digest
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        with urllib.request.urlopen(f"{ORIGIN}/{name}.onnx", timeout=90) as response:
            data = response.read(50000000)
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Unexpected M33 model: {name}")
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            part = Path(tmp) / digest
            part.write_bytes(data)
            part.replace(path)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def trajectory(f0):
    n = len(f0)
    c = np.zeros((1, n, 108), dtype="f4")
    c[:, :, [1, 17, 20, 39, 41]] = 1
    c[0, :, 32] = np.linspace(0, 1, n)
    c[0, :, 33] = np.log(n / 4)
    c[0, 0, 34] = c[0, -1, 35] = 1
    c[0, :, 40] = np.log2(f0 / 150) / 2
    c[0, :, 42:75] = POSE
    controls = session("IPA2Tract-Lite").run(
        ["m33_norm"], {"cond_108": c, "x_base_33": c[:, :, 42:75], "pin_mask_33": c[:, :, 75:]}
    )[0]
    return np.clip(controls[0], -1, 1)


def glottis(m, f0):
    size = len(f0) * 480
    rng = np.random.default_rng(20261203)

    def expand(a):
        coord = (np.arange(size) + 0.5) * (len(a) / size) - 0.5
        return np.interp(coord, np.arange(len(a)), a).astype("f4")

    pressure, flutter, diplophonia, register, air, shimmer = (
        expand((m[:, j] + 1) * 0.5) for j in (20, 26, 27, 29, 30, 32)
    )
    drive = expand(np.clip((m[:, 25] + 0.25) / 1.25, 0, 1))
    jitter = np.clip(expand(rng.standard_normal(len(f0) * 2).astype("f4")), -2, 2)
    rate = expand(f0) * (1 + jitter * (0.018 * np.maximum(flutter - 0.25, 0) + 0.036 * diplophonia))
    cycles = np.cumsum(rate.astype(float) / 24000)
    phase = 2 * np.pi * (cycles % 1).astype("f4").astype(float)
    tilt = np.clip(0.042 + 0.080 * register + 0.085 * air - 0.028 * expand(m[:, 28]), 0.015, 0.24)
    k = np.arange(1, 65, dtype="f4")
    taper = np.ones_like(k)
    taper[-12:] = 0.5 * (1 + np.cos(np.linspace(0, np.pi, 12, dtype="f4")))
    modal = k ** -0.85
    pulse = np.exp(-0.085 * (k - 1))
    modal /= modal.sum()
    pulse /= pulse.sum()
    sine, cosine = np.zeros(size, "f4"), np.zeros(size, "f4")
    for j in range(64):
        weight = taper[j] * np.clip((11520 - rate * (j + 1)) / 960, 0, 1)
        sine += np.sin(phase * (j + 1)).astype("f4") * weight * np.exp(-tilt * j) * modal[j]
        cosine += np.cos(phase * (j + 1)).astype("f4") * weight * pulse[j]
    blend = np.clip(diplophonia * 1.15 + np.maximum(78 - rate, 0) / 58 * 0.85, 0, 1)
    source = (1 - blend) * sine + blend * cosine * 1.25
    half = 2 * np.pi * ((cycles / 2) % 1).astype("f4")
    third = 2 * np.pi * ((cycles / 3) % 1).astype("f4")
    source *= 1 - 0.4 * diplophonia * (1 - np.cos(half))
    source *= 1 - 0.2 * diplophonia * np.clip((rate - 160) / 140, 0, 1) * (1 - np.cos(third))
    table = rng.random(4096, dtype="f4") * 2 - 1
    source *= 1 + 0.36 * shimmer * table[cycles.astype(int) % 4096]
    source += (0.75 * np.sin(half) + 0.25 * np.sin(third)) * (0.14 * diplophonia)
    return source * drive * (0.3 + 0.7 * pressure), rng.standard_normal(size).astype("f4")


def filtered_noise(envelope, noise):
    cep = np.fft.irfft(np.clip(envelope.T, -11.5, 2.5)).astype("f4")
    cep[:, 1:512] *= 2
    cep[:, 513:] = 0
    logs = np.fft.rfft(cep)
    filt = np.fft.irfft(np.exp(np.clip(logs.real, -12, 3) + 1j * logs.imag))[:, :384].copy()
    filt[:, -48:] *= 0.5 * (1 + np.cos(np.linspace(0, np.pi, 48)))
    response = np.fft.rfft(filt, n=1024)
    blocks = np.lib.stride_tricks.sliding_window_view(np.pad(noise, (384, 400)), 1024)[::240]
    spectrum = np.fft.rfft(blocks)
    fade = 0.5 * (1 - np.cos(np.linspace(0, np.pi, 240)))
    left = np.fft.irfft(spectrum * response[:-1])[:, 384:624]
    right = np.fft.irfft(spectrum * response[1:])[:, 384:624]
    return ((1 - fade) * left + fade * right).ravel()


def synth(f0):
    m = trajectory(f0)
    source, noise = glottis(m, f0)
    window = np.hanning(1025)[:-1].astype("f4")
    blocks = np.lib.stride_tricks.sliding_window_view(np.pad(source, 512, mode="reflect"), 1024)[::240]
    spec = np.fft.rfft(blocks * window).T.astype("complex64")
    mag = np.sqrt(spec.real ** 2 + spec.imag ** 2 + 1e-7)
    inputs = {
        "m33_norm": m[None], "f0_hz": f0[None], "voiced": np.ones_like(f0)[None],
        "spk_emb": np.zeros((1, 512), "f4"), "exc_log_mag": np.log(mag)[None],
    }
    names = ["log_mag", "delta_cos", "delta_sin", "free_cos", "free_sin", "noise_log_mag"]
    level, dc, ds, fc, fs, air = [a[0] for a in session("Tract2Vox-Lite").run(names, inputs)]
    lift = m[np.rint(np.linspace(0, len(f0) - 1, len(blocks))).astype(int), 19]
    if np.max(abs(lift)) > 0.15:
        cep = np.fft.irfft(level, axis=0)
        cep[22:-21] = 0
        env = np.fft.rfft(cep, axis=0).real
        freq = np.arange(513, dtype="f4")
        for j, h in enumerate(lift):
            scale = np.exp(0.22 * np.sign(h) * max(abs(h) - 0.15, 0) / 0.85)
            if abs(scale - 1) > 0.0001:
                level[:, j] += np.interp(freq / scale, freq, env[:, j]) - env[:, j]
                air[:, j] = np.interp(freq / scale, freq, air[:, j])
    rotated = spec / mag * (dc + 1j * ds) + fc + 1j * fs
    output = np.exp(level) * rotated / np.sqrt(abs(rotated) ** 2 + 1e-7)
    frames = np.fft.irfft(output.T) * window
    y = np.zeros(len(source) + 1024)
    norm = np.zeros_like(y)
    for j, frame in enumerate(frames):
        start = j * 240
        y[start:start + 1024] += frame
        norm[start:start + 1024] += window ** 2
    x = y[512:-512] / norm[512:-512] + filtered_noise(air, noise)
    fir = np.sinc(np.arange(-30, 31) / 3) * np.kaiser(61, 5)
    up = np.zeros(2 * len(x))
    up[::2] = np.clip(x, -1, 1)
    samples = np.convolve(up, fir * (2 / fir.sum()), "same")[::3]
    samples[:80] *= np.linspace(0, 1, 80)
    samples[-160:] *= np.linspace(1, 0, 160)
    if not np.isfinite(samples).all() or samples.std() < 1e-5:
        raise ValueError("Invalid M33 output")
    return (samples * (0.055 / samples.std())).astype("f4")


def build(directory):
    import itertools
    from render import Reader

    reader = Reader()
    for size in range(4):
        for digits in itertools.product("123456", repeat=size):
            if size > 1 and len(set(digits)) == 1:
                continue
            key = "i" + "".join(digits)
            y = reader.synth(key)
            if not reader.m33_available:
                raise RuntimeError("M33 models unavailable")
            if abs(y).max() >= 1 or len(y) not in (3840, 4800):
                raise ValueError(key)
            (directory / key).write_bytes(np.rint(y * 32767).astype("<i2").tobytes())


if __name__ == "__main__":
    import sys

    build(Path(sys.argv[1]))
