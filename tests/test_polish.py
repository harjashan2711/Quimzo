r"""Tests for the polish upgrade: caption placement, hook title, cold open, tight pacing, motion, audio, ranking.

No network, no Gemini. Run:  .\.venv\Scripts\python.exe -m unittest discover -s tests
"""
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from clipforge import captions, captionstyles as cs
from clipforge.captions import Word

ROOT = Path(__file__).resolve().parent.parent


def W(spec):
    return [Word(a, b, t) for a, b, t in spec]


class Hook(unittest.TestCase):
    def events(self, text="Nobody tells you this about food", duration=20.0):
        return cs.hook_title_events(text, duration)

    def test_two_lines_of_ass_backing_and_text(self):
        back, front = self.events()
        self.assertIn(",HookF,hookbg,", back)
        self.assertIn(",HookF,hooktx,", front)
        self.assertIn(r"\p1", back)                                  # a drawn rounded rectangle
        self.assertIn(" b ", back)                                   # with curved corners
        self.assertIn("0:00:03.00", back)                            # the first 3 seconds
        self.assertIn(r"\fad(", front)

    def test_dark_backing_at_85_percent_opacity(self):
        back = self.events()[0]
        alpha = int(re.search(r"\\1a&H([0-9A-F]{2})&", back).group(1), 16)
        self.assertAlmostEqual(1 - alpha / 255, 0.85, delta=0.01)
        self.assertIn(r"\c&H000000&", back)

    def test_small_heavy_uppercase_with_one_yellow_word_up_to_six_words(self):
        front = self.events("one two three four five six seven eight")[1]
        shown = re.sub(r"\{[^}]*\}", "", front.split(",,", 1)[1]).replace(r"\N", " ")
        self.assertEqual(shown, shown.upper())
        self.assertLessEqual(len(shown.split()), 6)
        self.assertEqual(front.count(r"\c&H004AD5FF&"), 1)           # #FFD54A (BGR) on exactly one word
        size = int(re.search(r"\\fs(\d+)", front).group(1))
        self.assertLessEqual(size, cs.ass_size(cs.HOOK_EM, cs.MONT_EXTRABOLD))
        self.assertLess(size / 1920, 0.07)                           # small, not a headline

    def test_fixed_position_8_to_14_percent_from_the_top(self):
        back, front = self.events()
        top = int(re.search(r"\\pos\(\d+,(\d+)\)", back).group(1))
        self.assertGreaterEqual(top / 1920, 0.08)
        self.assertLessEqual(top / 1920, 0.14)
        # the text sits inside the backing, centred on it
        cy = int(re.search(r"\\pos\(\d+,(\d+)\)", front).group(1))
        self.assertGreater(cy, top)

    def test_every_style_gets_the_hook_and_it_is_never_dropped_for_a_face(self):
        words = [Word(i * 0.5, i * 0.5 + 0.4, "w%d" % i) for i in range(30)]
        for style in ("F", "E", "A"):
            with tempfile.TemporaryDirectory() as d:
                f = Path(d) / "a.ass"
                captions.write_clip_captions(words, 0, 14.0, f, style=style, hook_title="Big claim about food")
                txt = f.read_text(encoding="utf-8")
                self.assertEqual(txt.count(",hookbg,"), 1)
                self.assertEqual(txt.count(",hooktx,"), 1)
        # the renderer's old face-avoiding mover only knows the old title: the new one is untouched by it
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "a.ass"
            captions.write_clip_captions(words, 0, 14.0, f, style="F", hook_title="Big claim about food")
            before = f.read_text(encoding="utf-8")
            self.assertIsNone(captions.place_hook_title(f, [(0, 0, 1080, 1200)]))
            self.assertEqual(f.read_text(encoding="utf-8"), before)

    def test_placement_move_leaves_the_hook_alone(self):
        from clipforge import placement
        words = [Word(i * 0.5, i * 0.5 + 0.4, "w%d" % i) for i in range(30)]
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "a.ass"
            captions.write_clip_captions(words, 0, 14.0, f, style="F", hook_title="Big claim about food")
            text = f.read_text(encoding="utf-8")
            moved = placement.apply(text, 1400)
            hook = [r for r in moved.splitlines() if ",hook" in r]
            self.assertEqual(hook, [r for r in text.splitlines() if ",hook" in r])
            self.assertTrue(all(r"\pos(540,1400)" in r for r in moved.splitlines() if ",F,c" in r))

    def test_local_fallback_title_from_the_clip_title(self):
        from clipforge import autoclip
        words = []
        t = 0.0
        for s in ["Why does this one trick work so well?", "It saves hours every single week for everyone."] * 6:
            for tok in s.split():
                words.append(Word(round(t, 2), round(t + .4, 2), tok))
                t += .5
        raw = [{"start": 0.0, "end": 24.0, "title": "The one trick that saves hours", "hook": "", "reason": "", "score": 70}]
        moments, _ = autoclip.select_moments(raw, words, 200.0, 1)
        self.assertEqual(moments[0].hook_title, "The one trick that saves hours")


class PlacementLower(unittest.TestCase):
    def test_f_is_never_moved_to_the_upper_third(self):
        from clipforge import placement
        words = [Word(i * 0.45, i * 0.45 + 0.4, "word%d" % i) for i in range(40)]
        f = Path(tempfile.mkdtemp()) / "a.ass"
        captions.write_clip_captions(words, 0, 18.0, f, style="F")
        events = placement.parse_events(f.read_text(encoding="utf-8"))
        for box in [(0, 0, 1080, 1920), (0, 300, 1080, 900), (0, 1000, 1080, 1800), (100, 700, 980, 1700)]:
            mouths = placement.mouth_samples([(t * 0.5, [box]) for t in range(36)], 18.0)
            y, note = placement.choose(events, mouths, cs.F_CENTER_Y)
            self.assertGreaterEqual(y, cs.F_CENTER_Y, note)
            self.assertLessEqual(y + max(e["h"] for e in events) / 2, placement.LOWEST_BLOCK_BOTTOM)
            self.assertNotIn("upper", note)


class ColdOpen(unittest.TestCase):
    def moment(self, a, b):
        from clipforge import autoclip
        return autoclip.Moment(100.0, 140.0, "t", "", "", 80, cold_start=a, cold_end=b)

    def words(self):
        out, t = [], 100.0
        for s in ("Hello and welcome to this talk about habits.", "Here is the thing nobody tells you about discipline.",
                  "It is freedom and it always was freedom for me.", "And so we go on with more details here today.",
                  "That is how you win every single day of your life.") * 2:
            for tok in s.split():
                out.append(Word(round(t, 2), round(t + 0.33, 2), tok))
                t += 0.4
            t += 0.3
        return out

    def test_schema_and_prompt_ask_for_the_line_in_the_same_request(self):
        from clipforge import autoclip
        props = autoclip.RESPONSE_SCHEMA["items"]["properties"]
        self.assertIn("cold_open_start", props)
        self.assertIn("cold_open_end", props)
        self.assertNotIn("cold_open_start", autoclip.RESPONSE_SCHEMA["items"]["required"])
        self.assertIn("cold_open_start", autoclip.build_prompt([(0.0, 5.0, "Hello there.")], 3, 100.0))

    def test_parsed_from_the_selection_answer(self):
        from clipforge import autoclip
        words = self.words()
        raw = [{"start": 100.0, "end": 140.0, "title": "T", "hook": "", "hook_title": "Big claim", "reason": "",
                "score": 80, "cold_open_start": 108.0, "cold_open_end": 111.5}]
        moments, _ = autoclip.select_moments(raw, words, 300.0, 1)
        self.assertEqual((moments[0].cold_start, moments[0].cold_end), (108.0, 111.5))

    def test_valid_line_is_snapped_to_words(self):
        from clipforge import autoclip
        words = self.words()
        # the second sentence starts at about 103.6 s: "Here is the thing nobody tells you about discipline."
        start = next(w.start for w in words if w.text == "Here")
        m = self.moment(start + 0.05, start + 3.0)
        got = autoclip.validate_cold_open(m, words)
        self.assertIsNotNone(got)
        self.assertAlmostEqual(got[0], start, places=2)
        self.assertTrue(2.0 <= got[1] - got[0] <= 4.5)

    def test_invalid_lines_are_skipped(self):
        from clipforge import autoclip
        words = self.words()
        self.assertIsNone(autoclip.validate_cold_open(self.moment(None, None), words))              # missing
        self.assertIsNone(autoclip.validate_cold_open(self.moment(110.0, 109.0), words))            # backwards
        self.assertIsNone(autoclip.validate_cold_open(self.moment(100.2, 103.0), words))            # inside the first 3 s
        long_line = autoclip.validate_cold_open(self.moment(next(w.start for w in words if w.text == "Here"), next(w.start for w in words if w.text == "Here") + 10.0), words)                    # too long: cut back
        self.assertIsNotNone(long_line)
        self.assertLessEqual(long_line[1] - long_line[0], 4.5)
        self.assertIsNone(autoclip.validate_cold_open(self.moment(108.0, 108.8), words))            # too short
        self.assertIsNone(autoclip.validate_cold_open(self.moment(139.0, 141.0), words))            # at the very end
        start = next(w.start for w in words if w.text == "And")
        self.assertIsNone(autoclip.validate_cold_open(self.moment(start, start + 3.2), words))      # starts on "And"

    def test_captions_and_audio_stay_in_sync_with_a_prefix(self):
        from clipforge import pacing
        words = self.words()
        a = next(w.start for w in words if w.text == "Here")
        b = a + 3.4
        pre = pacing.prefix_words(words, a, b)
        self.assertTrue(pre and pre[0].start >= 0 and all(w.end <= (b - a) + 1e-6 for w in pre))
        self.assertEqual(pre[0].text, "Here")

    def test_render_with_a_prefix_has_the_right_length(self):
        import subprocess
        from clipforge import pacing
        from clipforge.checks import find_tools
        from clipforge.renderer import probe
        src = ROOT / "test_input.mp4"
        if not src.is_file():
            self.skipTest("test_input.mp4 missing")
        tools = find_tools()
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "o.mp4"
            cuts = [pacing.Cut(5.0, 6.0, "pause")]
            n = pacing.render_paced(tools.ffmpeg, src, 0.0, 12.0, cuts, out, prefix=(8.0, 11.0))
            self.assertAlmostEqual(n, 12.0 - 1.0 + 3.0, places=3)
            length, has_video = probe(tools.ffprobe, out)
            self.assertAlmostEqual(length, n, delta=0.15)


class TightPacing(unittest.TestCase):
    def setUp(self):
        from clipforge import pacing
        self.p = pacing

    def test_tight_cuts_pauses_over_045_to_about_012(self):
        w = W([(0, .4, "So"), (.5, .9, "this"), (1.0, 1.4, "works"), (2.0, 2.4, "really"), (2.5, 2.9, "well"),
               (3.0, 3.4, "today")])
        w[3:] = [Word(x.start - 0.02, x.end - 0.02, x.text) for x in w[3:]]       # the gap is 0.58 s: under 0.6
        light = self.p.plan_cuts(w, 0, 6.0, None, "light")
        tight = self.p.plan_cuts(w, 0, 6.0, None, "tight")
        self.assertEqual(light, [])                                  # a 0.6 s gap is not over 0.6 s
        self.assertEqual(len(tight), 1)
        c = tight[0]
        self.assertAlmostEqual((1.98 - 1.4) - (c.end - c.start), 0.12, places=2)

    def test_breaths_between_sentences_are_trimmed_in_tight_mode_only(self):
        w = W([(0, .4, "It"), (.5, .9, "works."), (1.48, 1.88, "Then"), (1.98, 2.38, "we"), (2.48, 2.88, "go"),
               (2.98, 3.38, "home")])
        self.assertEqual(self.p.plan_cuts(w, 0, 6.0, None, "light"), [])
        tight = self.p.plan_cuts(w, 0, 6.0, None, "tight")
        self.assertEqual([c.kind for c in tight], ["pause"])         # the 0.6 s breath after "works." -> 0.12 s

    def test_false_starts_lose_the_first_repeat(self):
        w = W([(0, .4, "Well"), (.5, .9, "so"), (1.0, 1.4, "I,"), (1.5, 1.9, "I"), (2.0, 2.4, "think"),
               (2.5, 2.9, "it"), (3.0, 3.4, "works.")])
        cuts = self.p.plan_cuts(w, 0, 6.0, None, "tight")
        self.assertEqual([c.kind for c in cuts], ["falsestart"])
        kept = [x.text for x in self.p.retime(w, 0, 6.0, cuts)]
        self.assertEqual(kept.count("I,") + kept.count("I"), 1)
        self.assertEqual(self.p.plan_cuts(w, 0, 6.0, None, "light"), [])
        # a deliberate repeat of a long word is left alone
        w2 = W([(0, .4, "It"), (.5, .9, "was"), (1.0, 1.4, "very"), (1.5, 1.9, "very"), (2.0, 2.4, "good"), (2.5, 2.9, "indeed")])
        self.assertEqual(self.p.plan_cuts(w2, 0, 6.0, None, "tight"), [])

    def test_fillers_still_go_in_both_modes(self):
        w = W([(0, .4, "So"), (.5, .9, "I"), (1.0, 1.4, "um"), (1.5, 1.9, "think"), (2.0, 2.4, "so"), (2.5, 2.9, "yes")])
        for mode in ("light", "tight"):
            self.assertEqual([c.kind for c in self.p.plan_cuts(w, 0, 6.0, None, mode)], ["filler"])

    def test_default_pacing_is_tight_and_off_switches_exist(self):
        from clipforge import autoclip
        p = autoclip.build_parser()
        self.assertEqual(p.parse_args(["x.mp4"]).pacing_mode, "tight")
        self.assertEqual(p.parse_args(["x.mp4", "--pacing", "light"]).pacing_mode, "light")
        self.assertEqual(p.parse_args(["x.mp4", "--pacing", "off"]).pacing_mode, "off")
        self.assertEqual(p.parse_args(["x.mp4", "--no-pacing"]).pacing_mode, "off")
        self.assertFalse(p.parse_args(["x.mp4"]).cold_open)
        self.assertTrue(p.parse_args(["x.mp4", "--cold-open"]).cold_open)

    def test_click_check_lengthens_the_fade_where_the_level_jumps(self):
        from clipforge import audiolevel as al
        profile = [-40.0] * 100 + [-15.0] * 100
        calm, jumpy = self.p.join_fades(profile, [2.0, 5.0])         # 5.0 s = window 100: -40 -> -15 dB
        self.assertEqual(calm, self.p.FADE)
        self.assertEqual(jumpy, self.p.FADE_LOUD)
        self.assertEqual(self.p.join_fades(None, [1.0]), [self.p.FADE])

    def test_a_face_jump_gets_a_punch_in_and_pieces_alternate(self):
        segs = [(0.0, 2.0), (2.5, 4.5), (5.0, 7.0), (7.5, 9.5)]
        # the face jumps sideways at every cut
        def at(t, x):
            return {"t": t, "faces": [(x, 0.2, 0.1, 0.2, 1.0)]}
        samples = [at(1.95, 0.20), at(2.55, 0.50), at(4.45, 0.50), at(5.05, 0.20), at(6.95, 0.20), at(7.55, 0.50)]
        z = self.p.jump_zooms(segs, samples, 16 / 9)
        self.assertIsNone(z[0])
        self.assertIsNotNone(z[1])
        self.assertAlmostEqual(z[1][0], self.p.PUNCH_IN)
        self.assertIsNone(z[2])                                      # alternates: no zoom right after a zoomed piece
        self.assertIsNotNone(z[3])
        # a steady face, or no scan at all, changes nothing
        steady = [at(1.95, 0.30), at(2.55, 0.31), at(4.45, 0.30), at(5.05, 0.30), at(6.95, 0.30), at(7.55, 0.31)]
        self.assertEqual(self.p.jump_zooms(segs, steady, 16 / 9), [None] * 4)
        self.assertEqual(self.p.jump_zooms(segs, None, 16 / 9), [None] * 4)

    def test_punch_in_render_keeps_the_frame_size(self):
        from clipforge import pacing
        from clipforge.checks import find_tools
        from clipforge.renderer import probe
        src = ROOT / "test_input.mp4"
        if not src.is_file():
            self.skipTest("test_input.mp4 missing")
        import subprocess
        tools = find_tools()
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "o.mp4"
            cuts = [pacing.Cut(4.0, 5.0, "pause"), pacing.Cut(8.0, 9.0, "pause")]
            zooms = [None, (pacing.PUNCH_IN, 0.5, 0.5), None]
            n = pacing.render_paced(tools.ffmpeg, src, 0.0, 12.0, cuts, out, zooms=zooms, size=(1920, 1080))
            self.assertAlmostEqual(n, 10.0, places=3)
            r = subprocess.run([tools.ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
                                "stream=width,height", "-of", "csv=p=0", str(out)], capture_output=True, text=True)
            self.assertEqual(r.stdout.strip(), "1920,1080")


class Motion(unittest.TestCase):
    def fr(self, seconds=12.0, fps=30.0, face=True, close=False, mode="fill", reason="face"):
        from clipforge.framing import Shot
        n = int(seconds * fps)
        crop_w = 0.316
        subjects = {}
        if face:
            span = 0.62 if close else 0.20
            for i in range(0, n, 3):
                subjects[i] = (0.5, 0.45, 0.55, 0.5, 0.5 - span / 2, 0.5 + span / 2)
        return SimpleNamespace(
            times=[i / fps for i in range(n)], offsets=[0.342] * n, tops=[0.0] * n, heights=[1.0] * n, crop_w=crop_w,
            fps=fps, shots=[Shot(0.0, seconds, mode, reason)], debug={"subjects": subjects})

    def test_modes_and_defaults(self):
        from clipforge import autoclip, motion
        self.assertEqual(autoclip.build_parser().parse_args(["x.mp4"]).motion, "subtle")
        for m in ("off", "subtle", "lively"):
            self.assertEqual(autoclip.build_parser().parse_args(["x.mp4", "--motion", m]).motion, m)
        self.assertIsNone(motion.MODES["off"])
        self.assertEqual(motion.MODES["subtle"]["punch"], 0.05)
        self.assertEqual(motion.MODES["lively"]["punch"], 0.08)
        self.assertLessEqual(motion.MODES["lively"]["push_max"], 0.04)
        self.assertEqual(motion.MODES["subtle"]["gap"], 6.0)

    def test_off_changes_nothing(self):
        from clipforge import motion
        fr = self.fr()
        before = list(fr.heights)
        self.assertEqual(motion.apply(fr, [3.0, 8.0], "off")["punches"], 0)
        self.assertEqual(fr.heights, before)

    def test_slow_push_in_is_3_to_6_percent_over_a_long_shot(self):
        from clipforge import motion
        fr = self.fr(seconds=12.0)
        st = motion.apply(fr, [], "subtle")
        self.assertEqual(st["pushed"], 1)
        zoom_end = 1.0 / fr.heights[-1]
        self.assertTrue(1.03 <= zoom_end <= 1.06, zoom_end)
        zooms = [1.0 / h for h in fr.heights]
        self.assertEqual(zooms, sorted(zooms))                        # eases in, never backs out
        steps = [abs(b - a) for a, b in zip(zooms, zooms[1:])]
        self.assertLess(max(steps), 0.002)                            # no jerk from frame to frame

    def test_short_shots_get_no_push(self):
        from clipforge import motion
        fr = self.fr(seconds=3.0)
        motion.apply(fr, [], "lively")
        self.assertEqual(set(fr.heights), {1.0})

    def test_punch_ins_on_key_words_are_5_percent_subtle_8_lively_and_6_seconds_apart(self):
        from clipforge import motion
        keys = [2.0, 3.0, 4.0, 5.0, 7.5, 9.0, 12.5, 13.0, 15.0, 19.5, 24.0, 30.0]
        peaks = {}
        for mode, amp in (("subtle", 0.05), ("lively", 0.08)):
            fr = self.fr(seconds=36.0)
            st = motion.apply(fr, keys, mode)
            times = motion.punch_times(keys, 36.0, 6.0)
            self.assertEqual(st["punches"], len(times))
            self.assertTrue(all(b - a >= 6.0 for a, b in zip(times, times[1:])))
            zooms = [1.0 / h for h in fr.heights]
            peaks[mode] = max(zooms[int(t * 30): int((t + 1.2) * 30)] and zooms[int(t * 30): int((t + 1.2) * 30)][0] or 0 for t in times)
            self.assertLessEqual(max(zooms), 1.0 + 0.04 + amp + 0.005)       # push-in plus punch, nothing more
            self.assertGreaterEqual(max(zooms), 1.0 + amp * 0.9)
        self.assertGreater(len(motion.punch_times(keys, 36.0, 6.0)), 1)

    def test_faces_stay_fully_in_the_window_and_the_centre_is_kept(self):
        from clipforge import motion
        fr = self.fr(seconds=14.0)
        motion.apply(fr, [3.0, 8.0], "lively")
        for i, (off, top, hh) in enumerate(zip(fr.offsets, fr.tops, fr.heights)):
            cw = fr.crop_w * hh
            self.assertGreaterEqual(0.45, off - 1e-6) if False else None
            self.assertLessEqual(off, 0.45)                           # face left edge 0.45 stays inside
            self.assertGreaterEqual(off + cw, 0.55)                   # face right edge stays inside
            self.assertGreaterEqual(0.4 - 0.1 + 1e-6, top - 1e-6) if False else None
            self.assertLessEqual(top, 0.4)                            # head top 0.4 stays inside
            self.assertGreaterEqual(top + hh, 0.6)
            self.assertTrue(0 <= off <= 1 - cw + 1e-9 and 0 <= top <= 1 - hh + 1e-9)

    def test_a_close_up_where_the_face_fills_the_frame_is_not_zoomed(self):
        from clipforge import motion
        fr = self.fr(seconds=12.0, close=True)
        motion.apply(fr, [3.0, 8.0], "lively")
        self.assertEqual(set(fr.heights), {1.0})

    def test_blurred_and_vertical_shots_are_left_alone(self):
        from clipforge import motion
        for kw in ({"mode": "blur"}, {"reason": "vertical"}):
            fr = self.fr(seconds=12.0, **kw)
            motion.apply(fr, [3.0], "lively")
            self.assertEqual(set(fr.heights), {1.0})

    def test_key_times_are_collected_from_the_captions(self):
        words = [Word(i * 0.45, i * 0.45 + 0.4, w) for i, w in enumerate(
            "when the money moves at the speed of discipline you win two more days and spend 500 dollars".split())]
        keys = []
        with tempfile.TemporaryDirectory() as d:
            captions.write_clip_captions(words, 0, 12.0, Path(d) / "a.ass", style="F", key_times_out=keys)
        self.assertGreaterEqual(len(keys), 3)
        self.assertEqual(keys, sorted(keys))

    def test_captions_stay_at_one_fixed_height_whatever_the_motion(self):
        words = [Word(i * 0.45, i * 0.45 + 0.4, "money%d" % i) for i in range(30)]
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "a.ass"
            captions.write_clip_captions(words, 0, 14.0, f, style="F")
            ys = {int(m) for m in re.findall(r"\\pos\(\d+,(\d+)\)", f.read_text(encoding="utf-8"))}
        self.assertEqual(len(ys), 1)


class AudioPolish(unittest.TestCase):
    def test_voice_eq_and_compression_are_in_the_chain_and_can_be_switched_off(self):
        from clipforge import audiofix
        from clipforge.checks import find_tools
        src = ROOT / "test_input.mp4"
        if not src.is_file():
            self.skipTest("test_input.mp4 missing")
        tools = find_tools()
        on = audiofix.plan(tools.ffmpeg, src, 0.0, 6.0, True)
        off = audiofix.plan(tools.ffmpeg, src, 0.0, 6.0, False)
        self.assertIn("acompressor", on["filter"])
        self.assertIn("equalizer", on["filter"])
        self.assertNotIn("acompressor", off["filter"])
        self.assertIn("loudnorm", off["filter"])                      # the loudness step stays
        self.assertTrue(on["voice_eq"] and not off["voice_eq"])

    def test_target_is_14_lufs_and_a_true_peak_under_minus_1_5(self):
        from clipforge import audiofix
        self.assertEqual(audiofix.TARGET_LUFS, -14.0)
        self.assertLessEqual(audiofix.TARGET_TP, -1.5)

    def test_noise_reduction_only_when_clearly_present(self):
        from clipforge import audiofix
        self.assertEqual(audiofix.noise_filter({"floor_db": -47.0, "speech_db": -20.0, "snr_db": 27.0}), "")   # mild
        self.assertEqual(audiofix.noise_filter({"floor_db": -40.0, "speech_db": -14.0, "snr_db": 30.0}), "")   # decent SNR
        self.assertIn("afftdn", audiofix.noise_filter({"floor_db": -36.0, "speech_db": -17.0, "snr_db": 19.0}))

    def test_eq_does_not_break_the_render_and_hits_the_loudness_target(self):
        from clipforge import audiofix
        from clipforge.checks import find_tools
        from clipforge.renderer import render_vertical
        src = ROOT / "test_input.mp4"
        if not src.is_file():
            self.skipTest("test_input.mp4 missing")
        tools = find_tools()
        plan = audiofix.plan(tools.ffmpeg, src, 0.0, 6.0)
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "o.mp4"
            render_vertical(tools.ffmpeg, src, out, 0.0, 6.0, layout="blur", audio_filter=plan["filter"])
            after = audiofix.loudness_of(tools.ffmpeg, out)
        self.assertAlmostEqual(after["lufs"], -14.0, delta=1.5)
        self.assertLessEqual(after["true_peak"], -1.4)


class Selection(unittest.TestCase):
    def test_context_dependent_openings_score_low(self):
        from clipforge import hooks
        self.assertGreater(hooks.context_free("Nobody tells you the truth about discipline."), 0.9)
        self.assertLess(hooks.context_free("And like I said earlier, it was a bit different."), 0.3)
        self.assertLess(hooks.context_free("They went there because of that thing."), 0.6)

    def test_payoff_endings(self):
        from clipforge import hooks
        good = hooks.payoff_strength("So that's why discipline is long-term freedom.")
        question = hooks.payoff_strength("So what do you think about that?")
        trailing = hooks.payoff_strength("And then we started to talk about the")
        intro = hooks.payoff_strength("Now let's talk about the next topic:")
        self.assertGreater(good, 0.75)
        self.assertLess(question, good)
        self.assertLess(trailing, 0.4)
        self.assertLess(intro, 0.3)

    def test_ranking_weights_still_sum_to_one_and_new_signals_count(self):
        from clipforge import ranking
        self.assertAlmostEqual(sum(ranking.WEIGHTS.values()), 1.0, places=6)
        self.assertIn("payoff", ranking.WEIGHTS)
        self.assertIn("context", ranking.WEIGHTS)
        solid = ranking.combine(80, {"hook": 0.9, "context": 1.0, "payoff": 0.9, "face": 0.9})
        shaky = ranking.combine(80, {"hook": 0.9, "context": 0.1, "payoff": 0.2, "face": 0.9})
        self.assertGreater(solid, shaky + 3)

    def test_off_screen_speaker_is_penalised_harder(self):
        from clipforge import ranking
        self.assertGreaterEqual(ranking.GRAPHIC_PENALTY, 20.0)
        on = ranking.combine(80, {"face": 0.9, "no_face_share": 0.1})
        off = ranking.combine(80, {"face": 0.1, "no_face_share": 0.9})
        self.assertGreater(on - off, 30)

    def test_rank_moments_saves_the_new_signals(self):
        from clipforge import audiolevel, autoclip
        words = []
        t = 0.0
        for s in ["Nobody tells you the truth about discipline.", "It matters every single day of your life.",
                  "So that's why discipline is long-term freedom."] * 4:
            for tok in s.split():
                words.append(Word(round(t, 2), round(t + 0.4, 2), tok))
                t += 0.45
        m = autoclip.Moment(0.0, words[-1].end, "T", "", "", 80, hook_strength=0.8)
        orig = audiolevel.energy_profile
        audiolevel.energy_profile = lambda *a, **k: [-18.0] * 100
        try:
            autoclip.rank_moments([m], words, None, "ffmpeg", 1, share_fn=lambda mm: 0.0)
        finally:
            audiolevel.energy_profile = orig
        self.assertGreater(m.signals["payoff"], 0.7)
        self.assertGreater(m.signals["context"], 0.9)

    def test_follow_up_still_runs_when_the_first_request_gives_too_few_clips(self):
        from clipforge import autoclip
        words = []
        t = 0.0
        for s in ["Why does this one trick work so well for everyone?", "It saves hours every single week for all of us."] * 40:
            for tok in s.split():
                words.append(Word(round(t, 2), round(t + 0.4, 2), tok))
                t += 0.5
        lines = autoclip.transcript_lines(words)
        calls = []

        def fake_ask(key, model, prompt, budget=None, schema=None, models=None):
            calls.append(prompt[:20])
            if len(calls) == 1:
                return [{"start": 0.0, "end": 24.0, "title": "A", "hook": "", "reason": "", "score": 80}], "m"
            return [{"start": 100.0, "end": 124.0, "title": "B", "hook": "", "reason": "", "score": 78},
                    {"start": 200.0, "end": 224.0, "title": "C", "hook": "", "reason": "", "score": 77}], "m"
        orig = autoclip.ask_gemini
        autoclip.ask_gemini = fake_ask
        try:
            moments, _, _ = autoclip.pick_moments("k", None, words, lines, words[-1].end, 3)
        finally:
            autoclip.ask_gemini = orig
        self.assertEqual(len(calls), 2)                              # one selection, one follow-up
        self.assertEqual(len(moments), 3)

    def test_benchmark_cap_lets_the_follow_up_fail_gracefully(self):
        from clipforge import ClipforgeError, autoclip
        words = [Word(i * 0.5, i * 0.5 + 0.4, "w%d" % i) for i in range(10)]

        def ask(*a, **k):
            raise ClipforgeError("Gemini request limit for this benchmark reached (2).")
        orig = autoclip.ask_gemini
        calls = []

        def first_then_cap(key, model, prompt, budget=None, schema=None, models=None):
            calls.append(1)
            if len(calls) == 1:
                return [], "m"
            return ask()
        autoclip.ask_gemini = first_then_cap
        try:
            moments, rejected, _ = autoclip.pick_moments("k", None, words, [(0.0, 5.0, "Hi there.")], 5.0, 3)
        finally:
            autoclip.ask_gemini = orig
        self.assertEqual(moments, [])
        self.assertLessEqual(len(calls), 2)


if __name__ == "__main__":
    unittest.main()
