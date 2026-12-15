import sys
from pathlib import Path
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from articulation import close_oral_i, isolated_i_pose
from kf_ipa_synth.baseline import kf26_and_f0_to_m27
from kf_ipa_synth.phonetics import KF26_INDEX
from render import Reader


class M33Test(unittest.TestCase):
    def test_contours(self):
        reader = Reader()

        def pitch(x):
            power = abs(np.fft.rfft(x * np.hanning(len(x)), 16000))
            return 95 + np.argmax(power[95:310])

        for ipa, target in (("i", 176), ("i11", 140), ("i33", 176), ("i44", 198), ("i55", 223), ("i66", 250)):
            x = reader.synth(ipa)
            self.assertAlmostEqual(x.std(), 0.055, places=4)
            self.assertLess(abs(pitch(x[960:-960]) - target), 5, ipa)
            self.assertLess(abs(x[0]) + abs(x[-1]), 1e-6)
        for ipa, direction in (("i35", 1), ("i53", -1), ("i61", -1)):
            x = reader.synth(ipa)
            self.assertGreater(direction * (pitch(x[-1200:]) - pitch(x[:1200])), 20, ipa)
        for ipa, equivalent in (("i⁵⁵", "i5"), ("i¹¹", "i1"), ("i⁶⁶", "i666")):
            np.testing.assert_array_equal(reader.synth(ipa), reader.synth(equivalent))
        np.testing.assert_array_equal(reader.synth("i22/55", sandhi=True), reader.synth("i55"))

    def test_offline_fallback(self):
        reader = Reader()
        with patch("render.single_i", side_effect=OSError("offline")) as direct:
            with self.assertWarns(RuntimeWarning):
                first = reader.synth("i55")
            np.testing.assert_array_equal(reader.synth("i55"), first)
            direct.assert_called_once()

    def test_scope(self):
        reader = Reader()
        with patch("render.single_i", side_effect=lambda text, f0: np.ones(len(f0) * 320, "f4")) as direct:
            reader.synth("ni55 ɕi55 ʔi55 ĩ55 iᶻ55 iː55 iʔ55 iⁿ55 in55 ia55 ɪ55 i50 i405 i2145")
            reader.synth("i55", hz=190)
            reader.synth("i55 i35", separate=False)
            direct.assert_not_called()
            reader.synth("i i11 i35 i55 i61 i213")
            self.assertEqual([call.args[0] for call in direct.call_args_list],
                             ["i", "i11", "i35", "i55", "i61", "i213"])


class OralVowelTest(unittest.TestCase):
    def setUp(self):
        fallback = patch("render.use_m33", return_value=False)
        fallback.start()
        self.addCleanup(fallback.stop)

    def test_isolated_i_resonance(self):
        reader = Reader()
        for ipa in ("i", "i11", "i33", "i55", "i66"):
            x = reader.synth(ipa)[960:-960]
            power = abs(np.fft.rfft(x * np.hanning(len(x)), 16000)) ** 2
            self.assertGreater(power[2600:3400].sum(), power[800:1800].sum(), ipa)
            self.assertLess(power[4400:].sum() / power.sum(), 0.00025, ipa)

    def test_palatal_onset(self):
        reader = Reader()

        def centre(ipa):
            x = reader.synth(ipa)[:1600]
            power = abs(np.fft.rfft(x * np.hanning(len(x)), 16000))[2000:] ** 2
            return np.average(np.arange(2000, 8001), weights=power)

        for tone in ("", "55", "66"):
            palatal = centre("ɕi" + tone)
            self.assertLess(palatal + 700, centre("si" + tone))
            self.assertGreater(palatal, centre("ʃi" + tone) + 250)

        with patch("render.palatal_onset") as onset:
            reader.synth("si tɕi tɕʰi ɕy ɕa ɕiː ɕĩ ɕiᶻ ɕin")
            onset.assert_not_called()
            reader.synth("ni55 ɕi55 li55")
            onset.assert_called_once()

    def test_isolated_high_i_timbre(self):
        reader = Reader()

        def spectrum(x):
            middle = x[960:-960]
            power = abs(np.fft.rfft(middle * np.hanning(len(middle)), 16000)) ** 2
            return power / power.sum()

        neutral = spectrum(reader.synth("i"))
        for ipa, target in (("i44", 198), ("i55", 222), ("i66", 249)):
            x = reader.synth(ipa)
            self.assertEqual(len(x), 4800)
            power = spectrum(x)
            pitch = 120 + np.argmax(power[120:300])
            self.assertLessEqual(abs(pitch - target), 2, ipa)
            upper = abs(np.fft.rfft(x * np.hanning(len(x)), 16000)[2250:3550]) ** 2
            peak = np.convolve(upper, np.ones(41), mode="valid").max()
            self.assertLess(peak, 0.26 * upper.sum(), ipa)
            for band, limit in ((slice(2400, 3400), 3), (slice(4400, None), 5)):
                ratio = power[band].sum() / neutral[band].sum()
                self.assertLess(abs(10 * np.log10(ratio)), limit, ipa)

    def test_isolated_i_sustain(self):
        reader = Reader()
        for ipa in ("i", "i44", "i55", "i66"):
            x = reader.synth(ipa)
            envelope = np.convolve(x * x, np.hanning(641), "same")
            self.assertTrue(0.30 < envelope.argmax() / len(x) < 0.60, ipa)
            self.assertTrue(0.75 < x[2400:3040].std() / x[880:1520].std() < 1.2, ipa)
            core = x[960:-960]
            power = abs(np.fft.rfft(core * np.hanning(len(core)), 16000)) ** 2
            second = 2 * (100 + np.argmax(power[100:300]))
            ratio = power[second - 65 : second + 65].sum() / power.sum()
            self.assertTrue(0.02 < ratio < 0.20, ipa)

    def test_i_harmonics(self):
        reader = Reader()
        for ipa in ("i", "i44", "i55", "i66"):
            x = reader.synth(ipa)[960:-960]
            power = abs(np.fft.rfft(x * np.hanning(len(x)), 16000)) ** 2
            power /= power.sum()
            second = 2 * (100 + np.argmax(power[100:300]))
            self.assertGreater(power[second - 65:second + 65].sum(), 0.06, ipa)
            limit = 0.016 if ipa in ("i55", "i66") else 0.035
            self.assertTrue(0.008 < power[2350:3350].sum() < limit, ipa)

    def test_high_i_oral_contrast(self):
        reader = Reader()
        with patch("render.kf26_and_f0_to_m27", wraps=kf26_and_f0_to_m27) as encode:
            for tone in ("44", "55", "66"):
                x = reader.synth("i" + tone)[960:-960]
                opening = encode.call_args.args[0][:, KF26_INDEX["VO"]]
                self.assertLessEqual(opening.max(), -0.99, tone)
                power = abs(np.fft.rfft(x * np.hanning(len(x)), 16000)) ** 2
                power /= power.sum()
                self.assertTrue(0.0006 < power[1850:2350].sum() < 0.004, tone)
                self.assertGreater(power[3000:3600].sum(), 3 * power[2650:2950].sum(), tone)
                reader.synth("ĩ" + tone)
                nasal = encode.call_args.args[0][:, KF26_INDEX["VO"]]
                self.assertGreater(nasal.mean(), -0.75, tone)

    def test_checked_i(self):
        reader = Reader()
        for ipa in ("iʔ4", "iʔ5", "iʔ55", "iʔ66", "niʔ55", "ɕiʔ55", "ʔiʔ55"):
            x = reader.synth(ipa)
            vowel = x[-4160:-960]
            self.assertGreater(vowel[-640:].std(), 0.25 * vowel.std(), ipa)
            self.assertLess(x[-640:].std(), 0.01 * vowel.std(), ipa)
            upper = abs(np.fft.rfft(vowel * np.hanning(len(vowel)), 16000)[2250:3550]) ** 2
            peak = np.convolve(upper, np.ones(41), mode="valid").max()
            self.assertLess(peak, 0.26 * upper.sum(), ipa)
        self.assertTrue(np.array_equal(reader.synth("iʔ⁵"), reader.synth("iʔ55")))
        for ipa, sign in (("iʔ35", 1), ("iʔ53", -1), ("iʔ61", -1)):
            vowel = reader.synth(ipa)[:-960]
            def pitch(y):
                power = abs(np.fft.rfft(y * np.hanning(len(y)), 16000))
                return 100 + np.argmax(power[100:305])
            self.assertGreater(sign * (pitch(vowel[-960:]) - pitch(vowel[:960])), 20, ipa)

    def test_single_i_duration(self):
        reader = Reader()
        for ipa in ("i", "i4", "i⁵⁵", "i66", "i35", "i53"):
            self.assertEqual(len(reader.synth(ipa)), 4800, ipa)
        for ipa in ("i11", "i22", "i33", "i50", "i405", "ĩ55", "iᶻ55", "ɪ55"):
            self.assertEqual(len(reader.synth(ipa)), 3840, ipa)
        self.assertEqual(len(reader.synth("iʔ55")), 4160)
        joined = np.concatenate((reader.synth("i55"), np.zeros(1920), reader.synth("iʔ55")))
        np.testing.assert_array_equal(reader.synth("i⁵⁵/iʔ⁵⁵"), joined)

    def test_isolated_i_balance_scope(self):
        reader = Reader()
        with patch("render.balance_isolated_i", side_effect=lambda y, pitches, **kw: y) as balance:
            reader.synth("i11 i22 i33 i405 ɕi55 ʔi55 ĩ55 iᶻ55 iⁿ55 iː55 ia55 ɪ55")
            balance.assert_not_called()
            reader.synth("i i11 i55 i35")
            self.assertEqual(balance.call_count, 3)
            self.assertEqual([c.kwargs["high"] for c in balance.call_args_list], [False, True, True])
            balance.reset_mock()
            reader.synth("iʔ55 niʔ55 ɕiʔ55")
            self.assertEqual([c.kwargs["high"] for c in balance.call_args_list], [False] * 3)

    def test_isolated_high_i_contours(self):
        reader = Reader()

        def pitch(x):
            spectrum = abs(np.fft.rfft(x * np.hanning(len(x)), 16000))
            return 100 + np.argmax(spectrum[100:300])

        for ipa, direction in (("i35", 1), ("i53", -1), ("i61", -1)):
            x = reader.synth(ipa)
            change = pitch(x[-1200:]) - pitch(x[:1200])
            self.assertGreater(direction * change, 20, ipa)
        for level, falling in (("i44", "i43"), ("i55", "i54"), ("i66", "i65")):
            x = reader.synth(level)
            body = pitch(x[2080:2720])
            self.assertGreater(body - pitch(reader.synth(falling)[2080:2720]), 6, level)
            self.assertTrue(8 < body - pitch(x[-640:]) < 23, level)
            self.assertLess(x[-640:].std(), 0.26 * x[880:1520].std(), level)
        np.testing.assert_array_equal(reader.synth("i22/55", sandhi=True), reader.synth("i55"))
        np.testing.assert_array_equal(reader.synth("i22/55"), reader.synth("i22"))
        x = reader.synth("i405")
        middle = len(x) // 2
        self.assertLess(x[middle - 64 : middle + 64].std(), 0.08 * x.std())

    def test_isolated_high_i_scope(self):
        reader = Reader()
        with patch("render.isolated_i_reference") as guide:
            guide.side_effect = lambda p, spans, gate: (p, np.zeros_like(gate))
            reader.synth("i i11 i22 i33 ni55 ɕi55 ĩ55 iᶻ55 iⁿ55 iː55 ɪ55")
            self.assertTrue(all(not call.args[1] for call in guide.call_args_list))
            guide.reset_mock()
            reader.synth("i55 i11 i35")
            self.assertEqual([call.args[1] for call in guide.call_args_list], [[(0, 15)], [], [(0, 15)]])
            reader.synth("i55 i11 i35", separate=False)
            self.assertEqual(guide.call_args.args[1], [(0, 10), (20, 30)])

    def test_high_i_after_consonant(self):
        reader = Reader()

        def measure(x):
            vowel = x[-3840:][960:-960]
            power = abs(np.fft.rfft(vowel * np.hanning(len(vowel)), 16000)) ** 2
            return 120 + np.argmax(power[120:320]), power[4400:].sum() / power.sum()

        for ipa in ("ni55", "li66", "si55", "ɕi55"):
            with patch("render.ease_high_i", return_value=[]):
                before = reader.synth(ipa)
            after = reader.synth(ipa)
            self.assertEqual(after.size, before.size)
            old_pitch, old_high = measure(before)
            pitch, high = measure(after)
            self.assertLessEqual(abs(pitch - old_pitch), 2, ipa)
            self.assertLess(high, 0.35 * old_high, ipa)
            if ipa.startswith(("s", "ɕ")):
                ratio = np.std(np.diff(after[:1600])) / np.std(np.diff(before[:1600]))
                self.assertLess(abs(20 * np.log10(ratio)), 1, ipa)

    def test_high_i_scope(self):
        reader = Reader()
        for ipa in ("i", "i33", "ni11", "ĩ55", "iᶻ55", "iⁿ55", "iː55", "ɪ55"):
            with patch("render.ease_high_i", return_value=[]):
                before = reader.synth(ipa)
            np.testing.assert_array_equal(reader.synth(ipa), before, err_msg=ipa)

    def test_isolated_i(self):
        reader = Reader()
        original = reader.bank.raw_lookup_kf26("i")
        lower = reader.bank.raw_lookup_kf26("ɪ")
        target = isolated_i_pose(reader.bank)
        for name in ("TCY", "TCX", "JA"):
            j = KF26_INDEX[name]
            self.assertLess(lower[j], target[j])
            self.assertLess(target[j], original[j])
        self.assertEqual(target[KF26_INDEX["VO"]], original[KF26_INDEX["VO"]])

        def measure(x):
            middle = x[640:-640]
            power = abs(np.fft.rfft(middle * np.hanning(len(middle)), 16000)) ** 2
            pitch = 100 + np.argmax(power[100:300])
            return pitch, power[4400:].sum() / power.sum()

        for ipa in ("i", "i11", "i55", "i66"):
            with patch("render.isolated_i_pose", return_value=original), patch("render.soften_isolated_i"):
                before = reader.synth(ipa)
            after = reader.synth(ipa)
            self.assertEqual(before.size, after.size)
            f0, hiss = measure(before)
            pitch, high = measure(after)
            self.assertLessEqual(abs(f0 - pitch), 2, ipa)
            self.assertLess(high, 0.8 * hiss, ipa)

    def test_isolated_i_scope(self):
        reader = Reader()
        with patch("render.isolated_i_pose", wraps=isolated_i_pose) as pose:
            reader.synth("ɪ ĩ iᶻ iⁿ iː ni in iŋ ai ia")
            pose.assert_not_called()
            reader.synth("i55 ni i")
            self.assertEqual(pose.call_count, 2)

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
