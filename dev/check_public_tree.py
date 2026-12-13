import ast
import io
import subprocess
import tokenize
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = {
    "models/ipa2tract_lite.onnx": "40f389ba24e6a98707d9418b94522f8f56625003",
    "models/tract2vox_lite.onnx": "2b7d5d7ecb202a720fed3900efd487ecc63ec878",
}
CONFIG = {
    "models/canonical_ipa_poses_narrow.json",
    "models/gestures.json",
    "models/history.json",
    "models/jd2_starter_fallback_poses.json",
    "models/profile.json",
    "models/shengxian-tones.json",
}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def main():
    errors = []
    found = set()
    for entry in git("ls-files", "--stage", "-z").split(b"\0"):
        if not entry:
            continue
        info, path = entry.decode("utf8").split("\t", 1)
        mode, oid, stage = info.split()
        if mode not in {"100644", "100755"} or stage != "0":
            errors.append(path)
            continue
        if path in WEIGHTS:
            if oid != WEIGHTS[path]:
                errors.append(path)
            found.add(path)
            continue
        p = PurePosixPath(path)
        if not (
            path in CONFIG
            or path in {"README.md", "LICENSE", "dev/ipa.html.in"}
            or path in {"licenses/LICENSE", "licenses/THIRD_PARTY.md", ".gitignore", "requirements.txt"}
            or (p.suffix == ".py" and "models" not in p.parts)
        ):
            errors.append(path)
            continue
        blob = git("cat-file", "blob", oid)
        try:
            text = blob.decode("utf8")
            if p.suffix == ".py":
                tokens = tokenize.generate_tokens(io.StringIO(text).readline)
                if any(t.type == tokenize.COMMENT for t in tokens) or any(
                    isinstance(n, ast.Expr)
                    and isinstance(n.value, ast.Constant)
                    and isinstance(n.value.value, str)
                    for n in ast.walk(ast.parse(text, filename=path))
                ):
                    errors.append(path)
        except UnicodeDecodeError:
            errors.append(path)
        if b"\0" in blob:
            errors.append(path)
    errors.extend(WEIGHTS.keys() - found)
    if errors:
        raise SystemExit("Review staged files before publishing: " + ", ".join(sorted(set(errors))))
    print("Staged file types and both Lite model hashes verified. Review text changes separately.")


if __name__ == "__main__":
    main()
