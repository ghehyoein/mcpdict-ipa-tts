import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from history_inventory import recipes

from mcpdict import entries
from render import Reader, citation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("table", type=Path, help="MCPDict tools/tables/output/嵊縣.tsv")
    args = parser.parse_args()
    reader = Reader()
    assert reader.speaker.shape == (512,) and not reader.speaker.any()
    assert reader.history == recipes()
    raw = [s for _, s in entries(args.table)]
    syllables = sorted(set(map(citation, raw)))
    if not syllables:
        parser.error("没有找到嵊縣读音")
    failures = []

    def check(ipa):
        try:
            x = reader.synth(ipa)
            if not (len(x) and np.isfinite(x).all() and x.std() > 1e-5):
                raise ValueError("无有效输出")
        except (ValueError, RuntimeError, KeyError) as exc:
            failures.append((ipa, str(exc)))

    for ipa in syllables:
        check(ipa)
    for key in reader.gestures:
        check(key + "a")
    for key in reader.history:
        check(key + "a")
    for ipa in [
        "ŋ̍",
        "ŋ̩",
        "sɿ",
        "lᴇ",
        "t͡ʃʰyoʔ",
        "l̩",
        "rnuːb",
        "tˤemʔ",
        "ʔsro",
        "ni22 hɔ53",
        "kˤroŋ",
    ]:
        check(ipa)
    assert len(reader.synth("aː")) == 2 * len(reader.synth("a"))
    assert np.allclose(reader.synth("ŋ̍"), reader.synth("ŋ̩"))
    assert not np.allclose(reader.synth("sɿ"), reader.synth("sɨ"))
    try:
        reader.synth("未知")
    except ValueError:
        pass
    else:
        raise AssertionError("unknown input accepted")
    print(
        json.dumps(
            {
                "rows": len(raw),
                "citation_readings": len(syllables),
                "gestures": len(reader.gestures),
                "history": len(reader.history),
                "failures": failures,
            },
            ensure_ascii=False,
        )
    )
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
