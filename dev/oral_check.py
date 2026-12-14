import sys
from pathlib import Path
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from articulation import close_oral_i
from render import Reader


class OralVowelTest(unittest.TestCase):
    def test_plain_i_spectrum_and_pitch(self):
        reader = Reader()

        def measure(samples):
            vowel = samples[-3840:][768:-768]
            power = abs(np.fft.rfft(vowel * np.hanning(len(vowel)), 16000)) ** 2
            f0 = 120 + np.argmax(power[120:320])
            return f0, power[4400:].sum() / power.sum(), power[420:470].sum() / power.sum()

        for ipa in ("i55", "ni55", "mi55", "ki55", "ɕi55"):
            with patch("articulation.relax_i"):
                baseline = reader.synth(ipa)
            current = reader.synth(ipa)
            self.assertEqual(len(current), len(baseline))
            old_pitch, old_noise, old_second = measure(baseline)
            pitch, noise, second = measure(current)
            self.assertLessEqual(abs(pitch - old_pitch), 2, ipa)
            self.assertLess(noise, 0.6 * old_noise, ipa)
            self.assertGreater(second, old_second, ipa)

    def test_only_unmarked_i(self):
        reader = Reader()
        with patch("articulation.relax_i") as adjust:
            for ipa in ("ĩ", "iᶻ", "iᶽ", "iⁿ", "iᵑ", "iʰ", "iː", "ȋ", "ⁱa", "ɪ", "ɿ", "e"):
                reader.synth(ipa + "55")
            adjust.assert_not_called()
            reader.synth("ni55 iᶻ55 i22")
            self.assertEqual(adjust.call_count, 2)

    def test_oral_i_between_nasals_and_marked_vowels(self):
        labels = [('m', ''), ('i', ''), ('ŋ', ''), ('ĩ', ''), ('i', '̃'), ('a', ''), ('i', '')]
        events = [SimpleNamespace(ipa=ipa, raw_label=mark, start_sec=i/5, end_sec=(i+1)/5)
                  for i, (ipa, mark) in enumerate(labels)]
        tract = {(frame, 7): -0.6 for frame in range(70)}
        tract[63, 7] = -0.95
        close_oral_i(tract, events, 7)
        for frame in range(70):
            value = tract[frame, 7]
            if frame in range(12, 18) or frame >= 60:
                self.assertAlmostEqual(value, -0.95 if frame == 63 else -0.90)
            elif frame in (10, 11, 18, 19):
                self.assertAlmostEqual(value, -0.7 if frame in (10, 19) else -0.8)
            else:
                self.assertEqual(value, -0.6)


if __name__ == "__main__":
    unittest.main()
