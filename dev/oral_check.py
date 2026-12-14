import sys
from pathlib import Path
import unittest
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from articulation import close_oral_i


class OralVowelTest(unittest.TestCase):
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
