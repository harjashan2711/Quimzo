"""Tests for caption grouping/placement/colours, the blurred layout, speaker-based ranking and proofreading.

Gemini is always mocked; no key and no network. One smoke test renders a few seconds of test_input.mp4 with FFmpeg.
Run:  .\\.venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""

import io
import re
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from clipforge import ClipforgeError, autoclip, captions, renderer
from clipforge.captions import Word

ROOT = Path(__file__).resolve().parent.parent
CONNECTORS = {"and", "but", "or", "so", "because", "that", "which", "who", "if", "than", "then", "as", "of"}


def say(text, start=0.0, dur=0.3, gap=0.05):
    words, t = [], start
    for tok in text.split():
        words.append(Word(round(t, 3), round(t + dur, 3), tok))
        t += dur + gap
    return words


class Grouping(unittest.TestCase):
    def texts(self, sentence, **kw):
        return [c.text for c in captions.group_words(say(sentence, **kw))]

    def test_short_phrase_stays_together(self):
        self.assertEqual(self.texts("I think I know."), ["I think I know."])
        self.assertEqual(self.texts("I think I know how."), ["I think I know how."])

    SENTENCES = [
        "We went to the store and bought the biggest cake in the whole shop today.",
        "Nobody told me that this would be the hardest part of the whole job.",
        "I think I know how this works, and then we can move on to the next thing.",
        "So what we did was go to the store and buy a bunch of things for the party.",
        "It was never about the money, because we wanted to build something that lasts.",
        "We tried it twice but the second time was better than the first one.",
        "I really don't think that anybody expected it to turn out like this at all.",
        "The best thing about it is that you can start with nothing and still win.",
        "When I got home I realized that I had left my keys in the car again.",
        "Most people give up before they see the results of their hard work.",
    ]

    def test_captions_avoid_dangling_connectors_at_the_start(self):
        starts = 0
        for s in self.SENTENCES:
            caps = captions.group_words(say(s))
            # the first caption of a sentence can't avoid its own first word; a later one starts with a
            # connector only when joining it to the previous phrase would break the two-line limit
            bad = [c.text for c in caps[1:] if re.sub(r"[^a-z']", "", c.text.split()[0].lower()) in CONNECTORS]
            self.assertLessEqual(len(bad), 1, (s, bad))
            starts += len(bad)
        self.assertLessEqual(starts, 4)          # across ten sentences

    def test_captions_never_end_on_an_article_or_preposition(self):
        for s in self.SENTENCES:
            for c in captions.group_words(say(s))[:-1]:
                self.assertNotIn(c.text.split()[-1].lower().strip(",."),
                                 {"the", "a", "an", "of", "to", "and", "but", "or", "because"}, (s, c.text))

    def test_at_most_two_lines_and_limits(self):
        long = "Somehow the extraordinarily complicated international organisation decided differently."
        for c in captions.group_words(say(long)):
            lay = captions.layout_caption([captions._display_word(w.text) for w in c.words])
            self.assertLessEqual(lay.lines, 2)
            self.assertLessEqual(len(c.words), captions.MAX_WORDS)

    def test_readable_minimum_unless_speech_is_genuinely_fast(self):
        slow = captions.group_words(say("Right. Okay. Fine. Done.", dur=0.12, gap=0.8))
        for c in slow:
            self.assertGreaterEqual(c.end - c.start, captions.min_show_seconds(len(c.words)) - 1e-6)
        fast = captions.group_words(say("one two three four five six seven eight nine ten", dur=0.1, gap=0.0))
        for a, b in zip(fast, fast[1:]):
            self.assertLessEqual(a.end, b.start + 1e-9)        # never overlap: fast speech may be shorter

    def test_sentence_ends_and_pauses_always_start_a_new_caption(self):
        words = say("Good morning everyone.") + say("Welcome back", start=3.0)
        caps = captions.group_words(words)
        self.assertEqual(caps[0].text, "Good morning everyone.")
        self.assertEqual(caps[1].text, "Welcome back")


class ClipEnd(unittest.TestCase):
    def test_no_caption_runs_past_the_clip_end_and_late_words_are_dropped(self):
        words = say("This is a complete sentence here.", start=1.0) + say("Another one starts right now", start=4.5, dur=0.4)
        with tempfile.TemporaryDirectory() as d:
            lines = captions.write_clip_captions(words, 0.0, 6.0, Path(d) / "c.ass")
        self.assertTrue(lines)
        for start, end, text in lines:
            self.assertLessEqual(end, 6.0)
        spoken_late = [w for w in words if w.start >= 6.0 - 0.25]
        shown = " ".join(t for _, _, t in lines)
        for w in spoken_late:
            self.assertNotIn(w.text, shown.split())

    def test_a_word_starting_within_a_quarter_second_of_the_end_is_removed(self):
        words = say("A short sentence that finishes.", start=0.2) + [Word(5.8, 6.2, "Next")]
        with tempfile.TemporaryDirectory() as d:
            lines = captions.write_clip_captions(words, 0.0, 6.0, Path(d) / "c.ass")
        self.assertNotIn("Next", " ".join(t for _, _, t in lines))

    def test_stray_next_sentence_words_are_removed_from_the_captions_too(self):
        words = say("We finished the whole thing today.", start=0.2) + say("It was never", start=3.1)
        with tempfile.TemporaryDirectory() as d:
            lines = captions.write_clip_captions(words, 0.0, 4.2, Path(d) / "c.ass")
        text = " ".join(t for _, _, t in lines)
        self.assertIn("today.", text)
        self.assertNotIn("never", text)
        self.assertNotIn("It was", text)

    def test_a_clip_that_ends_mid_sentence_by_choice_keeps_its_words(self):
        words = say("one two three four five six seven eight", start=0.2)   # no punctuation at all
        with tempfile.TemporaryDirectory() as d:
            lines = captions.write_clip_captions(words, 0.0, 5.0, Path(d) / "c.ass")
        self.assertIn("seven", " ".join(t for _, _, t in lines))


class LagoonLook(unittest.TestCase):
    def ass(self, highlight="lagoon"):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "c.ass"
            captions.write_ass(captions.group_words(say("Nobody told me this would be hard.")), p, highlight)
            return p.read_text(encoding="utf-8")

    def test_lagoon_colours_and_no_pink(self):
        text = self.ass()
        self.assertIn("&H00D4E65F&", text)          # #5FE6D4 highlight
        self.assertIn("&H001C1A0E&", text)          # #0E1A1C dark text and outline
        self.assertIn("&H00FFFFFF&", text)          # white text
        self.assertNotIn("DD9BFF", text.upper())    # the old pink
        self.assertNotIn("FF9BDD", text.upper())

    def test_the_old_pink_option_name_now_gives_lagoon(self):
        self.assertEqual(self.ass("pink"), self.ass("lagoon"))
        self.assertNotIn("DD9BFF", self.ass("pink").upper())

    def test_highlighted_word_is_dark_text_on_the_mint(self):
        first = [l for l in self.ass().splitlines() if l.startswith("Dialogue")][0]
        self.assertRegex(first, r"\\c&H001C1A0E&\\3c&H00D4E65F&\\bord\d+")

    def test_each_caption_is_named_so_it_can_be_moved_as_one(self):
        rows = [l for l in self.ass().splitlines() if l.startswith("Dialogue")]
        self.assertTrue(all(re.match(r"Dialogue: 0,[^,]*,[^,]*,Caption,c\d+,", r) for r in rows))


class Placement(unittest.TestCase):
    def moved_y(self, zones):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "c.ass"
            captions.write_ass(captions.group_words(say("Nobody told me this would be hard.")), p)
            before = [int(m.group(1)) for m in re.finditer(r"\\pos\(\d+,(\d+)\)", p.read_text(encoding="utf-8"))]
            moved = captions.reposition_ass(p, lambda t0, t1: zones)
            after = [int(m.group(1)) for m in re.finditer(r"\\pos\(\d+,(\d+)\)", p.read_text(encoding="utf-8"))]
        return before, after, moved

    def test_nothing_moves_without_a_confident_zone(self):
        before, after, moved = self.moved_y([])
        self.assertEqual(before, after)
        self.assertEqual(moved, 0)

    def test_a_mouth_in_the_usual_place_moves_the_caption_away_but_inside_the_safe_area(self):
        before, after, moved = self.moved_y([(1180.0, 1420.0, 4.0)])
        self.assertGreater(moved, 0)
        for y in after:
            self.assertNotEqual(y, before[0])
            self.assertTrue(captions.SAFE_TOP <= y <= captions.SAFE_BOTTOM)
            half = 90
            self.assertFalse(1180 < y + half and y - half < 1420, y)    # no overlap with the mouth zone

    def test_a_mouth_higher_up_leaves_the_caption_in_the_lower_third(self):
        before, after, moved = self.moved_y([(300.0, 900.0, 4.0)])     # a close-up face well above the usual place
        self.assertEqual(moved, 0)
        self.assertEqual(before, after)
        self.assertTrue(all(y >= captions.LOWER_TOP for y in after))

    def test_a_caption_moves_above_a_persistent_text_strip_when_the_lower_third_is_blocked(self):
        before, after, moved = self.moved_y([(1200.0, 1400.0, 2.0)])
        self.assertGreater(moved, 0)
        self.assertTrue(all(y < before[0] for y in after))

    def test_close_up_mouth_covered_by_default_position_in_a_real_mapping(self):
        # a face box (fractions of the source) in a plain full-height crop, mapped to output pixels
        from types import SimpleNamespace
        fr = SimpleNamespace(times=[0.0], fps=30.0, offsets=[0.4], tops=[0.0], heights=[1.0], crop_w=0.316)
        scan = {"aspect": 1.78, "samples": [{"t": 0.0, "faces": [(0.45, 0.30, 0.18, 0.5)], "text": []},
                                            {"t": 0.5, "faces": [(0.45, 0.30, 0.18, 0.5)], "text": []}]}
        zones = renderer._caption_zones(scan, fr, 1.0)(0.0, 1.0)
        mouth = [z for z in zones if z[2] >= 3.0]
        self.assertTrue(mouth)
        y0, y1, _ = mouth[0]
        self.assertTrue(0 < y0 < y1 < 1920)
        _, after, _ = self.moved_y([(y0, y1, 4.0)])
        for y in after:
            self.assertFalse(y - 90 < y1 and y0 < y + 90, (y, y0, y1))


class BlurredLayout(unittest.TestCase):
    def test_zoom_changes_the_filter_only_when_asked(self):
        self.assertNotIn("iw*1.100", renderer.blur_layout(1.0))
        self.assertIn("iw*1.100", renderer.blur_layout(1.10))
        self.assertEqual(renderer.BLUR_LAYOUT, renderer.blur_layout(1.0))

    def test_enlarged_only_when_nothing_important_is_near_the_sides(self):
        clear = {"aspect": 1.78, "samples": [{"t": 0, "faces": [(0.4, 0.2, 0.2, 0.4)], "text": [(0.2, 0.7, 0.5, 0.05)]}]}
        self.assertEqual(renderer._blur_zoom(clear), renderer.BLUR_FG_ZOOM)
        edge_text = {"aspect": 1.78, "samples": [{"t": 0, "faces": [], "text": [(0.02, 0.1, 0.4, 0.05)]}]}
        self.assertEqual(renderer._blur_zoom(edge_text), 1.0)
        edge_face = {"aspect": 1.78, "samples": [{"t": 0, "faces": [(0.88, 0.2, 0.1, 0.3)], "text": []}]}
        self.assertEqual(renderer._blur_zoom(edge_face), 1.0)
        vertical = {"aspect": 0.5625, "samples": [{"t": 0, "faces": [], "text": []}]}
        self.assertEqual(renderer._blur_zoom(vertical), 1.0)
        self.assertEqual(renderer._blur_zoom(None), 1.0)    # unsure: unchanged layout


class SpeakerRanking(unittest.TestCase):
    def moments(self, n=6):
        return [autoclip.Moment(10.0 * i, 10.0 * i + 25, f"Clip {i}", "h", "r", 90 - i) for i in range(n)]

    def run_rank(self, shares, clips=3):
        ms = self.moments(len(shares))
        by_title = {m.title: s for m, s in zip(ms, shares)}
        buf = io.StringIO()
        with redirect_stdout(buf):
            out = autoclip.rank_by_speaker(ms, Path("x.mp4"), "ffmpeg", clips, share_fn=lambda m: by_title[m.title])
        return out, buf.getvalue()

    def test_graphic_heavy_clips_are_ranked_lower_and_it_is_logged(self):
        out, log = self.run_rank([0.9, 0.1, 0.8, 0.0, 0.2, 0.1], clips=3)
        self.assertEqual([m.title for m in out], ["Clip 1", "Clip 3", "Clip 4"])
        self.assertIn("mostly graphics", log)
        self.assertIn("Clip 0", log)
        self.assertIn("ranked #", log)

    def test_a_graphic_clip_is_still_used_when_there_is_no_better_one(self):
        out, log = self.run_rank([0.9, 0.1, 0.8], clips=3)
        self.assertEqual({m.title for m in out}, {"Clip 0", "Clip 1", "Clip 2"})
        self.assertEqual(out[0].title, "Clip 1")
        self.assertIn("no better valid clip", log)

    def test_clips_with_a_speaker_keep_their_score_order(self):
        out, log = self.run_rank([0.0, 0.1, 0.2, 0.3], clips=3)
        self.assertEqual([m.title for m in out], ["Clip 0", "Clip 1", "Clip 2"])
        self.assertNotIn("mostly graphics", log)

    def test_when_the_check_cannot_run_the_order_is_unchanged(self):
        out, log = self.run_rank([None, None, None, None], clips=3)
        self.assertEqual([m.title for m in out], ["Clip 0", "Clip 1", "Clip 2"])
        self.assertIn("skipped", log)

    def test_real_face_scan_separates_a_face_from_colour_bars(self):
        from clipforge import framing
        if not framing.available()[0] or not shutil.which("ffmpeg") or not (ROOT / "test_input.mp4").is_file():
            self.skipTest("needs OpenCV, FFmpeg and test_input.mp4")
        share = framing.no_face_share(framing.scan("ffmpeg", ROOT / "test_input.mp4", 2.0, 4.0, 1.0, False))
        self.assertEqual(share, 1.0)           # colour bars: no person anywhere


class Proofreading(unittest.TestCase):
    WORDS = say("I think we should go to the cafay and order some coffee today.", start=1.0)

    def run_proof(self, answer=None, error=None):
        def fake(key, model, prompt, budget=None, schema=None, models=None):
            self.sent = prompt
            if error:
                raise error
            return answer(prompt) if callable(answer) else answer, model

        with mock.patch.object(autoclip, "ask_gemini", fake):
            return autoclip.proofread_clip("k", "gemini-3.8-flash", self.WORDS, 0.0, 10.0)

    def fixed(self, prompt):
        words = [l.split("\t", 1)[1] for l in prompt.split("WORDS:\n")[1].strip().split("\n")]
        return [("cafe" if w == "cafay" else w) for w in words]

    def test_a_valid_answer_fixes_words_and_keeps_every_timing(self):
        out = self.run_proof(self.fixed)
        self.assertIsNotNone(out)
        self.assertEqual(len(out), len(self.WORDS))
        self.assertEqual([(w.start, w.end) for w in out], [(w.start, w.end) for w in self.WORDS])
        self.assertIn("cafe", [w.text for w in out])
        self.assertNotIn("cafay", [w.text for w in out])

    def test_only_the_clips_words_are_sent(self):
        self.run_proof(self.fixed)
        self.assertIn("cafay", self.sent)
        self.assertNotIn("Gemini API", self.sent)
        self.assertNotIn("transcript of the whole", self.sent.lower())

    def test_invalid_answers_keep_the_original_captions(self):
        n = len(self.WORDS)
        bad = [None, "text", [], ["x"] * (n - 1), ["x"] * (n + 1), ["two words"] * n, [""] * n, [1] * n,
               ["zzzzzz qq"] * n, ["totallydifferent"] * n]
        for answer in bad:
            self.assertIsNone(self.run_proof(answer), answer)

    def test_gemini_failure_keeps_the_original_captions(self):
        for err in (ClipforgeError("Gemini is busy"), TimeoutError("slow"), RuntimeError("boom")):
            self.assertIsNone(self.run_proof(error=err))

    def test_rewriting_many_words_is_not_proofreading(self):
        def rewrite(prompt):
            words = [l.split("\t", 1)[1] for l in prompt.split("WORDS:\n")[1].strip().split("\n")]
            return [w + "s" for w in words]
        self.assertIsNone(self.run_proof(rewrite))

    def test_captions_still_get_written_when_proofreading_fails(self):
        self.assertIsNone(self.run_proof(error=ClipforgeError("Gemini is busy")))
        with tempfile.TemporaryDirectory() as d:
            lines = captions.write_clip_captions(self.WORDS, 0.0, 10.0, Path(d) / "c.ass")
        self.assertTrue(lines)


@unittest.skipUnless(shutil.which("ffmpeg") and (ROOT / "test_input.mp4").is_file(), "needs FFmpeg and test_input.mp4")
class RenderSmoke(unittest.TestCase):
    def test_a_short_clip_renders_with_lagoon_captions(self):
        words = say("Nobody told me this would be so hard. It was never easy.", start=0.3, dur=0.3)
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            lines = captions.write_clip_captions([Word(w.start + 2, w.end + 2, w.text) for w in words], 2.0, 6.0, d / "c.ass")
            self.assertTrue(lines)
            self.assertLessEqual(max(e for _, e, _ in lines), 4.0)
            with redirect_stdout(io.StringIO()):
                renderer.render_vertical("ffmpeg", ROOT / "test_input.mp4", d / "out.mp4", 2.0, 4.0, captions=d / "c.ass")
            self.assertGreater((d / "out.mp4").stat().st_size, 10_000)


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe") and (ROOT / "test_input.mp4").is_file(),
                     "needs FFmpeg and test_input.mp4")
class PipelineSmoke(unittest.TestCase):
    """The whole Find-clips pipeline on a local test video, with transcription and Gemini mocked."""

    def test_job_succeeds_when_proofreading_fails_and_captions_stay_clean(self):
        import argparse
        import subprocess

        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            video = d / "long.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-stream_loop", "2", "-i", str(ROOT / "test_input.mp4"),
                            "-t", "45", "-c", "copy", str(video)], check=True)
            sentences = [(" ".join(f"word{i}x{j}" for j in range(8)) + ".", 3.0, 0.5) for i in range(12)]
            words, t = [], 0.5
            for text, dur, gap in sentences:
                toks = text.split()
                for k, tok in enumerate(toks):
                    words.append(Word(round(t + k * dur / len(toks), 3), round(t + (k + 1) * dur / len(toks) - 0.03, 3), tok))
                t += dur + gap
            raw = [{"start": 0.5, "end": 25.0, "title": "First idea", "hook": "h", "reason": "r", "score": 80}]
            calls = []

            def fake_ask(key, model, prompt, budget=None, schema=None, models=None):
                calls.append("proofread" if schema else "moments")
                if schema:
                    raise ClipforgeError("Gemini is busy")        # proofreading fails
                return raw, "gemini-3.8-flash"

            args = argparse.Namespace(source=str(video), clips=1, output_dir=str(d / "out"), model=None, layout="auto",
                                      prefer_fill=True, highlight="lagoon", language=None, proofread=True)
            buf = io.StringIO()
            with mock.patch.object(autoclip, "load_api_key", return_value=("k", "test")), \
                 mock.patch("clipforge.captions.require_faster_whisper"), \
                 mock.patch.object(autoclip, "transcript_for", return_value=(words, "en", False)), \
                 mock.patch.object(autoclip, "ask_gemini", fake_ask), \
                 mock.patch.dict("os.environ", {"CLIPFORGE_RESULT_FILE": str(d / "result.json")}), \
                 redirect_stdout(buf):
                autoclip.run_auto(args)            # must not raise
            log = buf.getvalue()
            self.assertEqual(calls, ["moments", "proofread"])
            self.assertIn("Caption proofreading: skipped", log)
            self.assertIn("Speaker check", log)         # colour bars have no face: the check ran and reported
            self.assertNotIn("Gemini is busy", log)     # the proofreading error text isn't shown
            import json
            result = json.loads((d / "result.json").read_text(encoding="utf-8"))
            self.assertEqual(len(result["clips"]), 1)
            clip = result["clips"][0]
            self.assertTrue(clip["captions"])
            length = clip["end"] - clip["start"]
            for start, end, text in clip["caption_lines"]:
                self.assertLessEqual(end, length + 0.01)
            self.assertTrue(Path(clip["file"]).is_file())
