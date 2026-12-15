import argparse
import base64
import gzip
import hashlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from check_public_tree import CONFIG, ROOT, WEIGHTS

PYODIDE = "https://registry.npmjs.org/pyodide/-/pyodide-0.27.7.tgz"
ORT = "https://registry.npmjs.org/onnxruntime-web/-/onnxruntime-web-1.22.0.tgz"
NUMPY = "https://cdn.jsdelivr.net/pyodide/v0.27.7/full/"
NOTICES = {
    "pyodide/pyodide/0.27.7/LICENSE": "1f256ecad192880510e84ad60474eab7589218784b9a50bc7ceee34c2b91f1d5",
    "python/cpython/v3.12.7/LICENSE": "3b2f81fe21d181c499c59a256c8e1968455d6689d269aa85373bfb6af41da3bf",
    "microsoft/onnxruntime/v1.22.0/LICENSE": "2f07c72751aed99790b8a4869cf2311df85a860b22ded05fa22803587a48922c",
    "microsoft/onnxruntime/v1.22.0/ThirdPartyNotices.txt": "e9e90971a8e75a9a8ac0c6412e29c1202d079998389915aa485f46c816c3b4cc",
}
MODULES = (
    "approximation", "articulation", "certain", "clarity", "modifiers", "prosody", "render",
    "kf_ipa_synth/__init__", "kf_ipa_synth/baseline", "kf_ipa_synth/m27_contract",
    "kf_ipa_synth/phonetics", "kf_ipa_synth/pose_bank", "kf_ipa_synth/schema",
    "kf_ipa_synth/text2ipa", "kf_ipa_synth/tract_backend",
)
DICTIONARY_MODULES = ("mcpdict", "sinoxenic", "jyutping", "dictionary_voice")


def fetch(url, digest):
    directory = os.environ.get("IPA_TTS_CACHE")
    if directory:
        path = Path(directory) / digest
        if path.is_file():
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() == digest:
                return data
    print(url, flush=True)
    with urllib.request.urlopen(url, timeout=90) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch: {url}")
    if directory:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return data


def package(url, digest, names):
    with tarfile.open(fileobj=io.BytesIO(fetch(url, digest)), mode="r:gz") as archive:
        return {Path(name).name: archive.extractfile("package/" + name).read() for name in names}


def adapt(source):
    source = source.replace("import onnxruntime as ort", "from js import infer")
    bridge = """class session:
    def __init__(self, path):
        self.key = path.name

    async def run(self, outputs, feeds):
        out = await infer(self.key, feeds)
        return [np.asarray(out.data.to_py(), dtype=np.float32).copy().reshape(out.dims.to_py())]


"""
    source = source[:source.index("def session(")] + bridge + source[source.index("def norm("):]
    for before, after, count in (
        ("def synth(", "async def synth(", 1),
        ("def _synth(", "async def _synth(", 1),
        ("= self._synth(", "= await self._synth(", 1),
        ("= self.tract.run(", "= (await self.tract.run(", 1),
        ("= self.vox.run(", "= (await self.vox.run(", 1),
        ("        )[0]", "        ))[0]", 2),
    ):
        if source.count(before) != count:
            raise ValueError(f"Check render.py browser adapter: {before}")
        source = source.replace(before, after)
    compile(source, "render.py", "exec")
    return source


def add_m33(archive):
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp) / "m33"
        directory.mkdir()
        python = sys.executable
        if any(importlib.util.find_spec(name) is None for name in ("numpy", "onnxruntime")):
            env = Path(tmp) / "build"
            subprocess.run([python, "-m", "venv", str(env)], check=True)
            python = str(env / ("Scripts/python.exe" if os.name == "nt" else "bin/python"))
            subprocess.run([
                python, "-m", "pip", "install", "--only-binary=:all:", "-r", str(ROOT / "requirements.txt"),
            ], check=True)
        subprocess.run([python, str(ROOT / "m33_i.py"), str(directory)], check=True)
        for clip in sorted(directory.iterdir()):
            archive.writestr(zipfile.ZipInfo("models/m33/" + clip.name), clip.read_bytes())


def engine(modules=None):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name in [n + ".py" for n in (modules or MODULES)] + sorted(CONFIG):
            content = (ROOT / name).read_bytes()
            if name == "render.py":
                content = adapt(content.decode("utf-8").replace("\r\n", "\n")).encode()
            archive.writestr(zipfile.ZipInfo(name), content)
        if modules is None or "render" in modules:
            add_m33(archive)
    return buffer.getvalue()


def resources(*, dictionary=False):
    assets = package(
        PYODIDE, "89d5d952675eb08e11286e52c7238f1248ce71726e896db9703e73bef23dc343",
        ["pyodide.js", "pyodide.asm.js", "pyodide.asm.wasm", "python_stdlib.zip", "pyodide-lock.json"],
    )
    assets.update(package(
        ORT, "e293551f9d36d003e293d0f2937fee7b3dfdcef76d71d1449b55e2d4157c7aea",
        ["dist/ort.wasm.min.js", "dist/ort-wasm-simd-threaded.mjs", "dist/ort-wasm-simd-threaded.wasm"],
    ))
    numpy = json.loads(assets["pyodide-lock.json"])["packages"]["numpy"]
    name = numpy["file_name"]
    assets[name] = fetch(NUMPY + name, numpy["sha256"])
    notices = [
        b"mcpdict-ipa-tts GPL-3.0-or-later https://github.com/ghehyoein/mcpdict-ipa-tts",
        b"VoxFigura https://github.com/Nephelium/VoxFigura",
        b"M33 IPA2Tract-Lite v4 / Tract2Vox-Lite V5, c9488a3e933343b6c50f2e0bcd84d7b68387d231",
        b"Pyodide 0.27.7 https://github.com/pyodide/pyodide/tree/0.27.7",
        b"Python 3.12.7 / NumPy 2.0.2 / ONNX Runtime Web 1.22.0",
    ]
    for path in ("LICENSE", "licenses/LICENSE", "licenses/THIRD_PARTY.md"):
        notices.append((ROOT / path).read_bytes())
    for path, digest in NOTICES.items():
        url = "https://raw.githubusercontent.com/" + path
        notices.extend([url.encode(), fetch(url, digest)])
    with zipfile.ZipFile(io.BytesIO(assets[name])) as wheel:
        notices.extend(wheel.read(fn) for fn in wheel.namelist() if "LICENSE" in fn)
    assets["licenses"] = b"\n\n".join(notices)
    assets["source"] = engine(MODULES + DICTIONARY_MODULES if dictionary else MODULES)
    for path, expected in WEIGHTS.items():
        model = (ROOT / path).read_bytes()
        if hashlib.sha1(b"blob %d\0" % len(model) + model).hexdigest() != expected:
            raise ValueError(f"Unexpected model: {path}")
        assets[Path(path).name] = model
    return assets


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path, nargs="?", default=Path("MCPDict-IPA.html"))
    output = parser.parse_args().output
    if output.suffix.lower() != ".html":
        parser.error("Expected an .html output path")
    template = Path(__file__).with_name("ipa.html.in").read_text("utf-8")
    payload = {
        key: base64.b64encode(gzip.compress(value, compresslevel=3, mtime=0)).decode()
        for key, value in resources().items()
    }
    output.write_text(template.replace("%%DATA%%", json.dumps(payload)), encoding="utf-8")
    print(output.resolve(), output.stat().st_size)


if __name__ == "__main__":
    main()
