r"""Focused tests for the quality upgrade phases (pacing, hooks, audio, framing, captions, ranking).

No network, no Gemini, no Whisper. Run:  .\.venv\Scripts\python.exe -m unittest discover -s tests
"""
import unittest

from clipforge.captions import Word


def W(spec):
    return [Word(a, b, t) for a, b, t in spec]


class Pacing(unittest.TestCase):
    def setUp(self):
        from clipforge import pacing
        self.p = pacing
        self.words = W([(0, .4, "So"), (.5, .9, "I"), (1.0, 1.4, "um"), (1.5, 1.9, "think"), (3.0, 3.4, "this"),
                        (3.5, 3.9, "works."), (4.0, 4.4, "Great.")])

    def test_long_pause_shortened_to_breathing_room(self):
        cuts = self.p.plan_cuts(self.words, 0, 6.0)
        pause = [c for c in cuts if c.kind == "pause"][0]
        gap = 3.0 - 1.9
        self.assertAlmostEqual(gap - (pause.end - pause.start), self.p.KEEP_PAUSE, places=2)

    def test_filler_removed_but_like_and_you_know_kept(self):
        cuts = self.p.plan_cuts(self.words, 0, 6.0)
        self.assertEqual([c.kind for c in cuts].count("filler"), 1)
        w = W([(0, .4, "It"), (.5, .9, "was"), (1.0, 1.4, "like"), (1.5, 1.9, "you"), (2.0, 2.4, "know"),
               (4.0, 4.4, "good.")])
        cuts = self.p.plan_cuts(w, 0, 6.0)
        self.assertTrue(all(c.kind == "pause" for c in cuts))

    def test_retimed_words_follow_the_cuts(self):
        cuts = self.p.plan_cuts(self.words, 0, 6.0)
        out = self.p.retime(self.words, 0, 6.0, cuts)
        self.assertNotIn("um", [w.text for w in out])
        self.assertEqual([w.text for w in out], ["So", "I", "think", "this", "works.", "Great."])
        gaps = [b.start - a.end for a, b in zip(out, out[1:])]
        self.assertTrue(all(g <= self.p.MAX_PAUSE for g in gaps))
        starts = [w.start for w in out]
        self.assertEqual(starts, sorted(starts))

    def test_quiet_check_keeps_laughter(self):
        from clipforge import audiolevel as al
        loud = [-20.0] * 200                      # the whole clip is loud: a 'pause' with loud audio is not silence
        self.assertEqual([c for c in self.p.plan_cuts(self.words, 0, 6.0, loud) if c.kind == "pause"], [])
        quiet_gap = [-20.0] * 200
        for i in range(int(1.9 / al.WINDOW), int(3.0 / al.WINDOW)):
            quiet_gap[i] = -60.0
        self.assertEqual(len([c for c in self.p.plan_cuts(self.words, 0, 6.0, quiet_gap) if c.kind == "pause"]), 1)

    def test_nothing_to_cut_and_head_tail_untouched(self):
        w = W([(0.0, .4, "Hello"), (.5, .9, "there"), (1.0, 1.4, "friend.")])
        self.assertEqual(self.p.plan_cuts(w, 0, 3.0), [])
        w = W([(2.0, 2.4, "Hello"), (2.5, 2.9, "there"), (3.0, 3.4, "friend.")])
        self.assertEqual(self.p.plan_cuts(w, 0, 6.0), [])      # a long lead-in is not "inside" the clip


class Hooks(unittest.TestCase):
    def test_strength_prefers_standalone_hooks(self):
        from clipforge import hooks
        strong = hooks.hook_strength("Why do 90% of people get this wrong? Here is the reason.")
        weak = hooks.hook_strength("And that is why it was a bit different.")
        greeting = hooks.hook_strength("Hey guys welcome back to the channel today.")
        self.assertGreater(strong, 0.7)
        self.assertLess(weak, 0.4)
        self.assertLess(greeting, strong)
        self.assertEqual(hooks.hook_strength(""), 0.0)

    def test_clean_title_limits(self):
        from clipforge import hooks
        t = hooks.clean_title("This {is} a very long title that goes on and on forever \n 🔥")
        self.assertLessEqual(len(t.split()), 6)
        self.assertNotIn("{", t)
        self.assertEqual(hooks.clean_title("", fallback="Is TikTok food worth it today friends"), "Is TikTok food worth it today")

    def test_schema_and_prompt_ask_for_hook_title_in_the_same_request(self):
        from clipforge import autoclip
        props = autoclip.RESPONSE_SCHEMA["items"]["properties"]
        self.assertIn("hook_title", props)
        self.assertNotIn("hook_title", autoclip.RESPONSE_SCHEMA["items"]["required"])
        self.assertIn("hook_title", autoclip.build_prompt([(0.0, 5.0, "Hello there.")], 3, 100.0))

    def test_title_event_and_file(self):
        import tempfile
        from pathlib import Path
        from clipforge import captions
        ev = captions.hook_title_event("Nobody tells you this about food", 20)
        self.assertIn("Hook", ev)
        self.assertIn("fad(", ev)
        self.assertIn("0:00:03.00", ev)
        self.assertIsNone(captions.hook_title_event("Hi", 1.0))
        words = W([(0.0, .4, "Hello"), (.5, .9, "there"), (1.0, 1.4, "friend."), (1.5, 1.9, "How"), (2.0, 2.4, "are"),
                   (2.5, 2.9, "you?")])
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "a.ass"
            lines = captions.write_clip_captions(words, 0, 8.0, f, hook_title="Big claim here")
            self.assertTrue(lines)
            txt = f.read_text(encoding="utf-8")
            self.assertEqual(txt.count(",Hook,hook,"), 1)
            self.assertIn("Style: Hook,", txt)
            g = Path(d) / "b.ass"
            captions.write_clip_captions(words, 0, 8.0, g)
            self.assertNotIn(",Hook,hook,", g.read_text(encoding="utf-8"))
            h = Path(d) / "c.ass"           # a title with no speech still gets a file
            self.assertEqual(captions.write_clip_captions([], 0, 8.0, h, hook_title="Only title"), [])
            self.assertIn(",Hook,hook,", h.read_text(encoding="utf-8"))

    def test_selection_keeps_title_and_penalises_context_openings(self):
        from clipforge import autoclip
        words = []
        t = 0.0
        sentences = ["Why does this one trick work so well?", "It saves hours every single week for everyone."] * 6
        for s in sentences:
            for tok in s.split():
                words.append(Word(round(t, 2), round(t + .4, 2), tok)); t += .5
        # same score: the standalone question opening should come first
        raw = [{"start": 0.0, "end": 24.0, "title": "B", "hook": "", "hook_title": "Second pick here", "reason": "", "score": 70},
               {"start": 0.0, "end": 24.0, "title": "A", "hook": "", "hook_title": "<b>One trick</b> {x}", "reason": "", "score": 70}]
        moments, _ = autoclip.select_moments(raw, words, 200.0, 2)
        self.assertTrue(moments)
        self.assertNotIn("{", moments[0].hook_title)
        self.assertGreater(moments[0].hook_strength, 0.6)


class Audio(unittest.TestCase):
    def test_noise_reduction_only_for_noisy_audio(self):
        from clipforge import audiofix
        self.assertEqual(audiofix.noise_filter({"floor_db": -62.0, "speech_db": -18.0, "snr_db": 44.0}), "")   # clean
        self.assertEqual(audiofix.noise_filter({"floor_db": -48.0, "speech_db": -10.0, "snr_db": 38.0}), "")   # high SNR
        noisy = audiofix.noise_filter({"floor_db": -37.0, "speech_db": -17.0, "snr_db": 20.0})
        self.assertIn("afftdn", noisy)
        self.assertEqual(audiofix.noise_filter(None), "")

    def test_plan_builds_two_pass_filter_and_render_hits_target(self):
        import tempfile
        from pathlib import Path
        from clipforge import audiofix
        from clipforge.checks import find_tools
        from clipforge.renderer import render_vertical
        src = Path(__file__).resolve().parent.parent / "test_input.mp4"
        if not src.is_file():
            self.skipTest("test_input.mp4 missing")
        tools = find_tools()
        plan = audiofix.plan(tools.ffmpeg, src, 0.0, 6.0)
        self.assertIsNotNone(plan)
        self.assertIn("measured_I=", plan["filter"])
        self.assertIn("linear=true", plan["filter"])
        self.assertIn(f"TP={audiofix.TARGET_TP}", plan["filter"])
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "o.mp4"
            render_vertical(tools.ffmpeg, src, out, 0.0, 6.0, layout="blur", audio_filter=plan["filter"])
            after = audiofix.loudness_of(tools.ffmpeg, out)
        self.assertAlmostEqual(after["lufs"], -14.0, delta=1.5)
        self.assertLessEqual(after["true_peak"], -1.0)


class Framing(unittest.TestCase):
    def two_people_samples(self, k=20, both=True):
        ss = []
        for i in range(k):
            faces = [(0.12, 0.30, 0.07, 0.14, 1.0)]
            if both or i < 2:
                faces.append((0.80, 0.32, 0.07, 0.14, 1.0))
            ss.append({"i": i * 3, "t": i * 0.1, "faces": faces, "motion": None})
        return ss

    def test_two_people_most_of_the_shot_get_a_stacked_split(self):
        from clipforge import framing
        crop_w = (1080 / 1920) * (1 / (16 / 9)) * (1920 / 1080) * 0.5625   # a 16:9 source: crop is ~0.316 of the width
        p = framing._people(self.two_people_samples(), 0.04, 16 / 9, 0.316, 4.0)
        self.assertEqual(p.kind, "split")
        (xa, ya, wa, ha), (xb, yb, wb, hb) = p.panels
        self.assertLess(xa, xb)                                   # left person on top
        for x, y, w, h in p.panels:
            self.assertTrue(0 <= x and x + w <= 1.0 and 0 <= y and y + h <= 1.0)
        # each face sits inside its own window, in the upper part of the panel
        self.assertTrue(xa <= 0.12 and 0.12 + 0.07 <= xa + wa)
        self.assertTrue(xb <= 0.80 and 0.80 + 0.07 <= xb + wb)

    def test_second_person_only_briefly_is_a_single_speaker_crop(self):
        from clipforge import framing
        p = framing._people(self.two_people_samples(both=False), 0.04, 16 / 9, 0.316, 4.0)
        self.assertEqual(p.kind, "fill")

    def test_two_close_people_share_one_crop(self):
        from clipforge import framing
        ss = [{"i": i, "t": i * 0.1, "faces": [(0.40, 0.30, 0.07, 0.14, 1.0), (0.50, 0.31, 0.07, 0.14, 1.0)],
               "motion": None} for i in range(20)]
        self.assertEqual(framing._people(ss, 0.04, 16 / 9, 0.316, 4.0).kind, "fill")

    def test_split_graph_renders_two_stacked_panels(self):
        import subprocess
        import tempfile
        from pathlib import Path
        from clipforge import framing, renderer
        from clipforge.checks import find_tools
        src = Path(__file__).resolve().parent.parent / "test_input.mp4"
        if not src.is_file():
            self.skipTest("test_input.mp4 missing")
        panels = ((0.05, 0.1, 0.3, 0.6), (0.6, 0.2, 0.3, 0.6))
        fr = framing.Framing(aspect=16 / 9, crop_w=0.316, fps=30.0,
                             shots=[framing.Shot(0.0, 1.5, "split", "two people", 1.0, panels),
                                    framing.Shot(1.5, 3.0, "blur", "no subject")])
        graph = renderer._filter(fr, "", 1.0)
        tools = find_tools()
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "o.mp4"
            r = subprocess.run([tools.ffmpeg, "-v", "error", "-y", "-i", str(src), "-t", "3", "-filter_complex", graph,
                                "-map", "[v]", "-an", str(out)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr[-500:])
            info = renderer.probe(tools.ffprobe, out)
            self.assertAlmostEqual(info[0], 3.0, delta=0.2)
        # captions are placed using the same mapping
        x0, y0, x1, y1 = renderer._to_output((0.1, 0.2, 0.05, 0.1), 0.5, fr, 16 / 9, 1.0)
        self.assertLess(y1, 960)                                  # the left person is in the top panel
        x0, y0, x1, y1 = renderer._to_output((0.65, 0.3, 0.05, 0.1), 0.5, fr, 16 / 9, 1.0)
        self.assertGreaterEqual(y0, 960)                          # the right person in the bottom one

    def test_low_res_source_gets_stronger_sharpening(self):
        from clipforge import renderer
        normal = renderer._filter(None, "", 1.0, low_res=False)
        low = renderer._filter(None, "", 1.0, low_res=True)
        self.assertNotIn("unsharp", normal)
        self.assertIn("unsharp", low)
        self.assertIn("flags=lanczos", normal)


class LivelyCaptions(unittest.TestCase):
    def test_emphasis_picks_numbers_names_and_strong_words_at_most_two(self):
        from clipforge.captions import pick_emphasis
        self.assertEqual(pick_emphasis("I paid 40 dollars for it".split()), {2})
        self.assertEqual(pick_emphasis("and then Gordon said never".split()), {2, 4})
        self.assertEqual(pick_emphasis("this was the best worst biggest scam ever".split()) & {0, 1}, set())
        self.assertLessEqual(len(pick_emphasis("never 100 Gordon best insane".split())), 2)
        self.assertEqual(pick_emphasis("so 100 percent".split()[:2]), set())      # under 3 words: nothing singled out
        self.assertEqual(pick_emphasis("I think so".split()), set())

    def test_lively_and_plain_styles(self):
        import tempfile
        from pathlib import Path
        from clipforge import captions
        words = W([(0.0, .4, "It"), (.5, .9, "cost"), (1.0, 1.4, "500"), (1.5, 1.9, "dollars.")])
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d) / "a.ass", Path(d) / "b.ass"
            captions.write_clip_captions(words, 0, 6.0, a)
            captions.write_clip_captions(words, 0, 6.0, b, emphasis=False)
            lively, plain = a.read_text(encoding="utf-8"), b.read_text(encoding="utf-8")
        mint = captions.LAGOON_MINT
        self.assertIn(r"{\c%s}500{\c%s}" % (mint, captions.WHITE), lively)
        self.assertNotIn(r"{\c%s}500{\c%s}" % (mint, captions.WHITE), plain)
        self.assertEqual(captions.pick_emphasis(["a", "b", "c"]), set())
        # the caption layout is unchanged: still two lines at most, same events
        self.assertEqual(lively.count("Dialogue:"), plain.count("Dialogue:"))


class Ranking(unittest.TestCase):
    def test_weights_sum_to_one_and_gemini_leads(self):
        from clipforge import ranking
        self.assertAlmostEqual(sum(ranking.WEIGHTS.values()), 1.0, places=6)
        self.assertEqual(max(ranking.WEIGHTS, key=ranking.WEIGHTS.get), "gemini")

    def test_missing_signals_do_not_lower_the_score(self):
        from clipforge import ranking
        self.assertEqual(ranking.combine(80, {}), 80.0)
        full = {"hook": 0.8, "face": 0.8, "energy": 0.8, "pace": 0.8, "reaction": 0.8}
        self.assertEqual(ranking.combine(80, full), 80.0)
        self.assertGreater(ranking.combine(80, {"hook": 1.0, "face": 1.0}), 80.0)
        self.assertLess(ranking.combine(80, {"hook": 0.0, "face": 0.0}), 80.0)

    def test_graphic_penalty_and_custom_weights(self):
        from clipforge import ranking
        a = ranking.combine(80, {"face": 0.2, "no_face_share": 0.8})
        b = ranking.combine(80, {"face": 0.2, "no_face_share": 0.3})
        self.assertAlmostEqual(b - a, ranking.GRAPHIC_PENALTY, places=1)
        self.assertEqual(ranking.combine(50, {"hook": 1.0}, {"gemini": 0.0, "hook": 1.0}), 100.0)

    def test_signal_shapes(self):
        from clipforge import audiolevel as al, ranking
        self.assertEqual(ranking.pace_signal(25, 10), 1.0)             # 2.5 words/s
        self.assertLess(ranking.pace_signal(10, 10), 0.2)              # 1 word/s
        self.assertEqual(ranking.pace_signal(60, 10), 0.0)             # 6 words/s
        self.assertGreater(ranking.energy_signal([-14.0] * 50), ranking.energy_signal([-30.0] * 50))
        self.assertIsNone(ranking.energy_signal(None))
        # two bursts of loud audio while nobody speaks = laughter/applause; music-level steady noise is not
        profile = [-45.0] * 200
        for a, b in ((60, 80), (120, 140)):                            # 1 s each
            for i in range(a, b):
                profile[i] = -15.0
        for i in range(0, 40):
            profile[i] = -15.0                                         # speech at the start
        words = W([(0.0, 2.0, "talking")])
        sig, bursts = ranking.reaction_signal(profile, words, 0.0, 10.0)
        self.assertEqual(bursts, 2)
        self.assertEqual(sig, 1.0)
        steady = [-15.0] * 200
        self.assertEqual(ranking.reaction_signal(steady, words, 0.0, 10.0)[1], 0)
        self.assertEqual(al.WINDOW, 0.05)

    def test_rank_moments_orders_by_combined_score_and_saves_signals(self):
        from clipforge import audiolevel, autoclip
        words = []
        for i in range(120):
            words.append(Word(i * 0.5, i * 0.5 + 0.4, "w%d" % i))
        a = autoclip.Moment(0.0, 25.0, "Mostly graphics", "", "", 82, hook_strength=0.3)
        b = autoclip.Moment(25.0, 50.0, "Talking head", "", "", 78, hook_strength=0.9)
        orig = audiolevel.energy_profile
        audiolevel.energy_profile = lambda *a_, **k: [-18.0] * 500
        try:
            out = autoclip.rank_moments([a, b], words, None, "ffmpeg", 2,
                                        share_fn=lambda m: 0.9 if m is a else 0.0)
        finally:
            audiolevel.energy_profile = orig
        self.assertEqual([m.title for m in out], ["Talking head", "Mostly graphics"])
        self.assertIn("face", b.signals)
        self.assertGreater(b.rank_score, a.rank_score)
        self.assertEqual(b.signals["gemini"], 0.78)

    def test_rank_moments_without_any_measurement_keeps_gemini_order(self):
        from clipforge import audiolevel, autoclip
        a = autoclip.Moment(0.0, 25.0, "A", "", "", 80)
        b = autoclip.Moment(25.0, 50.0, "B", "", "", 70)
        orig = audiolevel.energy_profile
        audiolevel.energy_profile = lambda *a_, **k: None
        try:
            out = autoclip.rank_moments([a, b], [], None, "ffmpeg", 2, share_fn=lambda m: None)
        finally:
            audiolevel.energy_profile = orig
        self.assertEqual([m.title for m in out], ["A", "B"])


if __name__ == "__main__":
    unittest.main()
