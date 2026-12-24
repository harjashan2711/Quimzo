r"""Tests for the caption presets (E editorial, F compact bold, A clean) and their key-word choice.

No network, no Gemini. Run:  .\.venv\Scripts\python.exe -m unittest discover -s tests
"""
import re
import tempfile
import unittest
from pathlib import Path

from clipforge import captions, captionstyles as cs
from clipforge.captions import Word

ROOT = Path(__file__).resolve().parent.parent
SPEECH = ("when the money moves at the speed of discipline you win two more days and Parkinson's Law says "
          "that work expands to fill the time you give it so spend 500 dollars on a prisoner of habit").split()


def speech(step=0.42, n=None):
    words = SPEECH[:n] if n else SPEECH
    return [Word(round(i * step, 2), round(i * step + step * 0.9, 2), w) for i, w in enumerate(words)]


def dialogues(path):
    return [r for r in Path(path).read_text(encoding="utf-8").splitlines() if r.startswith("Dialogue:")]


class Selection(unittest.TestCase):
    def test_style_names(self):
        self.assertEqual(cs.normalize_style("editorial"), "E")
        self.assertEqual(cs.normalize_style("F"), "F")
        self.assertEqual(cs.normalize_style("clean"), "A")
        self.assertEqual(cs.normalize_style(None), "default")
        with self.assertRaises(ValueError):
            cs.normalize_style("Z")

    def test_command_line_option_and_default(self):
        from clipforge import autoclip
        p = autoclip.build_parser()
        self.assertEqual(p.parse_args(["x.mp4"]).caption_style, "F")
        for name in ("E", "F", "A"):
            self.assertEqual(p.parse_args(["x.mp4", "--caption-style", name]).caption_style, name)
        with self.assertRaises(SystemExit):
            p.parse_args(["x.mp4", "--caption-style", "Z"])

    def test_default_style_output_is_unchanged(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d) / "a.ass", Path(d) / "b.ass"
            captions.write_clip_captions(speech(), 0, 12.0, a)
            captions.write_clip_captions(speech(), 0, 12.0, b, style="default")
            self.assertEqual(a.read_text(encoding="utf-8"), b.read_text(encoding="utf-8"))
            self.assertIn("Style: Caption,Archivo Black,148,", a.read_text(encoding="utf-8"))

    def test_fonts_and_licences_are_bundled(self):
        for f in ("Inter-Bold.otf", "Montserrat-ExtraBold.ttf", "Montserrat-Black.ttf", "OFL-Inter.txt", "OFL-Montserrat.txt"):
            self.assertTrue((ROOT / "clipforge" / "fonts" / f).is_file(), f)
        for lic in ("OFL-Inter.txt", "OFL-Montserrat.txt"):
            self.assertIn("SIL Open Font License", (ROOT / "clipforge" / "fonts" / lic).read_text(encoding="utf-8"))


class KeyWords(unittest.TestCase):
    def kind(self, text, after=True):
        pick = cs.pick_key_word(text.split(), after)
        return None if pick is None else (text.split()[pick[0]].strip(".,"), pick[1])

    def test_function_words_are_never_highlighted(self):
        banned = "when at the is a an of to and or but in on with for from by as are was were be it its this that".split()
        for w in banned:
            self.assertEqual(cs.key_word_candidates([w]), [], w)
        self.assertIsNone(cs.pick_key_word("when at the is".split()))
        self.assertIsNone(cs.pick_key_word("and then it was".split()))
        # across a lot of real-looking speech, none of the picks is a function word
        for i in range(0, len(SPEECH) - 4):
            k = cs.pick_key_word(SPEECH[i:i + 4], True)
            if k:
                self.assertNotIn(SPEECH[i:i + 4][k[0]].lower().strip(".,"), banned)

    def test_numbers_names_verbs_nouns(self):
        self.assertEqual(self.kind("spend 500 dollars now"), ("500", "number"))
        self.assertEqual(self.kind("so then Parkinson's Law says", after=False)[1], "name")
        self.assertEqual(self.kind("you should stop wasting"), ("stop", "verb"))
        self.assertEqual(self.kind("the best discipline"), ("discipline", "noun"))
        self.assertEqual(cs.pick_key_word("so I think".split()), None)

    def test_names_need_a_capital_inside_the_sentence(self):
        self.assertEqual(self.kind("Then the money moves", after=True)[1], "noun")      # "Then" starts a sentence: not a name
        self.assertEqual(self.kind("said Gordon yesterday", after=True)[1], "name")

    def test_one_key_word_per_caption(self):
        for c in cs.make_captions(speech(), 30):
            self.assertIsInstance(cs.clean_picker(c.text.split()), set)
            self.assertLessEqual(len(cs.clean_picker(c.text.split())), 1)


class Captioning(unittest.TestCase):
    def test_two_to_five_words_and_half_a_second(self):
        caps = cs.make_captions(speech(0.42), 30)
        for c in caps:
            n = len(c.text.split())
            self.assertTrue(cs.MIN_WORDS <= n <= cs.MAX_WORDS, c.text)
            self.assertGreaterEqual(c.end - c.start, cs.MIN_SHOW - 1e-6, c.text)
        for a, b in zip(caps, caps[1:]):
            self.assertLessEqual(a.end, b.start + 1e-6)                                  # never overlap

    def test_fast_speech_joins_captions_instead_of_flashing(self):
        caps = cs.make_captions(speech(0.18), 30)             # about 5.5 words a second
        self.assertTrue(all(c.end - c.start >= 0.49 for c in caps[:-1]))
        self.assertTrue(all(len(c.text.split()) <= 5 for c in caps))

    def test_nothing_past_the_clip_end(self):
        for style in ("E", "F", "A"):
            with tempfile.TemporaryDirectory() as d:
                f = Path(d) / "a.ass"
                lines = captions.write_clip_captions(speech(), 0, 9.0, f, style=style)
                self.assertTrue(lines)
                self.assertLessEqual(max(l[1] for l in lines), 9.0 + 1e-6)
                # a word that starts within 0.25 s of the end is dropped
                last_words = " ".join(l[2] for l in lines).split()
                late = [w.text for w in speech() if 9.0 - 0.25 <= w.start < 12.0]
                self.assertFalse(set(late) & set(last_words[-2:]) and late[0] in last_words)

    def test_lone_words_join_a_neighbour(self):
        words = [Word(0.0, 0.4, "Hello"), Word(0.5, 0.9, "there."), Word(2.0, 2.4, "Yes."), Word(3.5, 3.9, "good"),
                 Word(4.0, 4.4, "morning"), Word(4.5, 4.9, "everyone")]
        for c in cs.make_captions(words, 30):
            self.assertGreaterEqual(len(c.text.split()), 2)


class Presets(unittest.TestCase):
    def write(self, style, words=None, end=12.0):
        d = tempfile.mkdtemp()
        f = Path(d) / "a.ass"
        captions.write_clip_captions(words or speech(), 0, end, f, style=style)
        return f

    def test_editorial(self):
        f = self.write("E")
        txt = f.read_text(encoding="utf-8")
        self.assertIn("Style: E,Inter,", txt)
        self.assertIn(",-1,0,0,0,100,100,0,0,1,0,4,5,", txt)           # BorderStyle 1, no outline, soft shadow
        rows = dialogues(f)
        shown = " ".join(re.sub(r"\{[^}]*\}", "", r.split(",", 9)[9]) for r in rows)
        self.assertIn("money", shown)
        self.assertNotRegex(shown, r"\bMONEY\b")                       # lowercase sentence text
        small = cs.ass_size(cs.E_SMALL_EM, cs.INTER)
        sizes = [int(s) for s in re.findall(r"\\fs(\d+)", " ".join(rows))]
        self.assertEqual(min(sizes), small)
        self.assertGreaterEqual(max(sizes), 1.6 * small)               # a clearly larger key word
        self.assertLessEqual(max(sizes), 3.0 * small + 1)              # never more than 3x
        self.assertIn(r"\pos(540,%d)" % cs.E_CENTER_Y, rows[0])        # chest level
        self.assertAlmostEqual(cs.E_CENTER_Y / 1920, 0.585, places=2)
        self.assertNotIn("&H00%s&" % "5FE6D4", txt.replace("D4E65F", ""))   # key colours are BGR; checked below
        cols = set(re.findall(r"\\c(&H00[0-9A-F]{6}&)\\alpha&H00&", " ".join(rows)))
        self.assertTrue(cols <= {"&H00FFFFFF&", "&H004AD5FF&", "&H00E9F2AF&"}, cols)     # white, yellow, soft mint

    def test_editorial_names_and_numbers_are_yellow(self):
        words = [Word(i * 0.4, i * 0.4 + 0.35, w) for i, w in enumerate("spend 500 dollars on food".split())]
        txt = " ".join(dialogues(self.write("E", words, 6.0)))
        self.assertIn(r"\c&H004AD5FF&", txt)

    def test_compact_bold(self):
        f = self.write("F")
        txt = f.read_text(encoding="utf-8")
        self.assertIn("Style: F,Montserrat ExtraBold,", txt)
        rows = dialogues(f)
        shown = " ".join(re.sub(r"\{[^}]*\}", "", r.split(",", 9)[9]).replace(r"\N", " ") for r in rows)
        self.assertEqual(shown, shown.upper())                         # uppercase
        for r in rows:
            self.assertLessEqual(r.count(r"\N"), 1)                    # two lines at most
            y = int(re.search(r"\\pos\(\d+,(\d+)\)", r).group(1))
            self.assertGreaterEqual(y, 1060)                           # lower third
            blk = int(re.search(r"blk=(\d+)", r).group(1))
            self.assertLessEqual(y + blk / 2, 1440 + 40)               # above the platform's bottom area
        colours = [re.search(r"\\fnMontserrat Black\\fs\d+\\c(&H00[0-9A-F]{6}&)", r) for r in rows]
        colours = [m.group(1) for m in colours if m]
        self.assertEqual(set(colours), {"&H00D4E65F&", "&H004AD5FF&"})   # mint and yellow, alternating
        self.assertEqual(colours[0], "&H00D4E65F&")
        self.assertNotEqual(colours[0], colours[1])
        self.assertIn(r"\fs%d" % cs.ass_size(cs.F_EM, cs.MONT_EXTRABOLD), rows[0])

    def test_clean_is_55_percent_of_the_current_size(self):
        txt = self.write("A").read_text(encoding="utf-8")
        self.assertIn("Style: Caption,Archivo Black,%d," % round(148 * 0.55), txt)
        full = tempfile.mkdtemp()
        f = Path(full) / "a.ass"
        captions.write_clip_captions(speech(), 0, 12.0, f)
        self.assertIn("Style: Caption,Archivo Black,148,", f.read_text(encoding="utf-8"))

    def test_measured_text_size_fractions(self):
        # the sizes were measured on the references as fractions of the frame height; the presets are set from them
        em_f = cs.F_EM * 1920 / 1920
        cap_px = em_f * 1920 * cs.cap_height_em(cs.MONT_EXTRABOLD)
        self.assertAlmostEqual(cap_px / 1920, 29 / 1280, delta=0.0015)                  # F body capitals
        self.assertAlmostEqual(cap_px * cs.F_KEY_RATIO / 1920, 38.5 / 1280, delta=0.0035)   # F highlighted word
        asc = cs.E_SMALL_EM * 1920 * cs.cap_height_em(cs.INTER)
        self.assertAlmostEqual(asc / 1920, 33 / 1280 * 0.97, delta=0.004)               # E small text

    def test_every_preset_keeps_the_hook_title_available(self):
        for style in ("E", "F", "A"):
            with tempfile.TemporaryDirectory() as d:
                f = Path(d) / "a.ass"
                captions.write_clip_captions(speech(), 0, 12.0, f, hook_title="Nobody tells you", style=style)
                self.assertEqual(f.read_text(encoding="utf-8").count(",HookF,hooktx,"), 1)
                self.assertEqual(f.read_text(encoding="utf-8").count(",HookF,hookbg,"), 1)
                self.assertIn("Style: HookF,", f.read_text(encoding="utf-8"))


class Placement(unittest.TestCase):
    """One caption position per clip (fixed placement)."""

    def ass(self, style="F", words=None, end=12.0):
        f = Path(tempfile.mkdtemp()) / "a.ass"
        captions.write_clip_captions(words or speech(), 0, end, f, style=style)
        return f

    def ys(self, text):
        return {int(m) for m in re.findall(r"\\pos\(\d+,(\d+)\)", text)}

    def test_presets_are_marked_fixed_and_carry_their_block_size(self):
        from clipforge import placement
        for style in ("F", "E"):
            text = self.ass(style).read_text(encoding="utf-8")
            self.assertTrue(placement.is_fixed(text))
            events = placement.parse_events(text)
            self.assertGreater(len(events), 3)
            self.assertTrue(all(e["w"] > 0 and e["h"] > 0 for e in events))
        old = tempfile.mkdtemp()
        f = Path(old) / "a.ass"
        captions.write_clip_captions(speech(), 0, 12.0, f)
        self.assertFalse(placement.is_fixed(f.read_text(encoding="utf-8")))     # the older style is untouched

    def test_default_is_the_lower_third_for_f(self):
        from clipforge import placement
        events = placement.parse_events(self.ass("F").read_text(encoding="utf-8"))
        self.assertEqual({e["y"] for e in events}, {cs.F_CENTER_Y})
        self.assertGreaterEqual(cs.F_CENTER_Y, 1280)                         # the lower third of 1920 starts at 1280

    def mouths(self, boxes, duration=12.0):
        from clipforge import placement
        return placement.mouth_samples([(t * 0.5, [boxes]) for t in range(int(duration / 0.5))], duration)

    def test_default_spot_kept_when_the_mouth_is_covered_40_percent_or_less(self):
        from clipforge import placement
        events = placement.parse_events(self.ass("F").read_text(encoding="utf-8"))
        # a face high up: the mouth is never near the captions
        y, note = placement.choose(events, self.mouths((300, 300, 700, 700)), cs.F_CENTER_Y)
        self.assertEqual(y, cs.F_CENTER_Y)
        self.assertIn("usual place", note)
        self.assertIn("0%", note)

    def test_slightly_lower_is_used_when_the_default_covers_the_mouth_and_never_the_upper_third(self):
        from clipforge import placement
        events = placement.parse_events(self.ass("F").read_text(encoding="utf-8"))
        h = max(e["h"] for e in events)
        # a mouth zone that ends just below the default block: one step lower clears it
        top = cs.F_CENTER_Y - h / 2 - 20
        face = (200, top - 0.6 * 400, 880, top - 0.6 * 400 + 400 / 0.32 * 0.32)        # a 400 px tall face box
        mouth_bottom = face[1] + 0.92 * (face[3] - face[1])
        y, note = placement.choose(events, self.mouths(face), cs.F_CENTER_Y)
        self.assertGreaterEqual(y, cs.F_CENTER_Y)
        if y > cs.F_CENTER_Y:
            self.assertIn("slightly lower", note)
            self.assertIn("because the usual place covers the mouth", note)
            self.assertGreaterEqual(y - h / 2, mouth_bottom - 1)
        # never the upper third, even when the lower area is all mouth
        face2 = (100, 800, 980, 1900)
        y2, note2 = placement.choose(events, self.mouths(face2), cs.F_CENTER_Y)
        self.assertGreaterEqual(y2, cs.F_CENTER_Y)
        self.assertFalse(hasattr(placement, "UPPER_THIRD_Y"))
        self.assertNotIn("upper third", note2)

    def test_the_lowest_place_stays_inside_the_safe_margin(self):
        from clipforge import placement
        events = placement.parse_events(self.ass("F").read_text(encoding="utf-8"))
        h = max(e["h"] for e in events)
        y, _ = placement.choose(events, self.mouths((0, 0, 1080, 1920)), cs.F_CENTER_Y)
        self.assertLessEqual(y + h / 2, placement.LOWEST_BLOCK_BOTTOM)

    def test_when_nothing_is_clear_the_least_covered_place_is_used_and_logged(self):
        from clipforge import placement
        events = placement.parse_events(self.ass("F").read_text(encoding="utf-8"))
        two_faces = [(0, 700, 1080, 1700)]                                  # mouth zone covers the whole lower area
        mouths = placement.mouth_samples([(t * 0.5, two_faces) for t in range(24)], 12.0)
        y, note = placement.choose(events, mouths, cs.F_CENTER_Y)
        self.assertIn("no lower-third place keeps the mouth under", note)
        self.assertIn(y, [cs.F_CENTER_Y + d for d in (0, *placement.LOWER_STEPS)])

    def test_a_mouth_covered_only_part_of_the_clip_counts_by_share(self):
        from clipforge import placement
        events = placement.parse_events(self.ass("F").read_text(encoding="utf-8"))
        face = (100, 1000, 980, 1700)
        # the face is in the way for the first 30% of the clip only: 30% is within the 40% limit, the default stays
        samples = [(t * 0.5, [face] if t * 0.5 < 3.6 else []) for t in range(24)]
        mouths = placement.mouth_samples(samples, 12.0)
        mouths = [(t, b if t < 3.6 else []) for t, b in mouths]
        cover = placement.coverage(events, mouths, cs.F_CENTER_Y)
        self.assertLess(cover, 0.40)
        self.assertEqual(placement.choose(events, mouths, cs.F_CENTER_Y)[0], cs.F_CENTER_Y)

    def test_apply_puts_every_caption_at_one_height(self):
        from clipforge import placement
        text = self.ass("F").read_text(encoding="utf-8")
        self.assertEqual(self.ys(text), {cs.F_CENTER_Y})
        moved = placement.apply(text, 1460)
        self.assertEqual(self.ys(moved), {1460})
        self.assertEqual(moved.count("Dialogue:"), text.count("Dialogue:"))

    def test_missed_detections_are_bridged(self):
        from clipforge import placement
        samples = [(0.0, [(0, 0, 100, 100)]), (2.0, [])]
        m = placement.mouth_samples(samples, 2.0)
        self.assertTrue(m[0][1] and m[1][1] and m[2][1])           # carried forward for up to HOLD seconds
        self.assertFalse(m[3][1])

    def test_renderer_keeps_one_position_for_presets(self):
        import subprocess
        from clipforge.checks import find_tools
        from clipforge.renderer import render_vertical
        src = ROOT / "test_input.mp4"
        if not src.is_file():
            self.skipTest("test_input.mp4 missing")
        import io
        import contextlib
        tools = find_tools()
        with tempfile.TemporaryDirectory() as d:
            ass, out = Path(d) / "a.ass", Path(d) / "o.mp4"
            captions.write_clip_captions(speech(), 0, 8.0, ass, style="F")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                render_vertical(tools.ffmpeg, src, out, 0.0, 8.0, captions=ass, layout="blur")
            self.assertIn("one fixed place for the whole clip", buf.getvalue())
            self.assertNotIn("moved", buf.getvalue().replace("moved to", ""))
            self.assertTrue(out.is_file())

    def test_old_style_still_uses_per_caption_moves(self):
        f = Path(tempfile.mkdtemp()) / "a.ass"
        captions.write_clip_captions(speech(), 0, 12.0, f)
        moved = captions.reposition_ass(f, lambda t0, t1: [(1100.0, 1500.0, 4.0)])
        self.assertGreater(moved, 0)


class DefaultStyle(unittest.TestCase):
    def test_f_is_the_default_for_find_clips_and_manual_cuts(self):
        from clipforge import autoclip, cli
        self.assertEqual(autoclip.build_parser().parse_args(["x.mp4"]).caption_style, "F")
        self.assertEqual(cli.build_parser().parse_args(["x.mp4", "0:10", "0:40", "--captions"]).caption_style, "F")
        for name in ("E", "A", "classic", "F"):
            self.assertEqual(autoclip.build_parser().parse_args(["x.mp4", "--caption-style", name]).caption_style, name)
            self.assertEqual(cli.build_parser().parse_args(["x.mp4", "0:10", "0:40", "--caption-style", name]).caption_style, name)
        self.assertEqual(cs.normalize_style("classic"), "default")


class Rendering(unittest.TestCase):
    def test_presets_render_with_their_fonts(self):
        import subprocess
        from clipforge.checks import find_tools
        from clipforge.renderer import render_vertical
        src = ROOT / "test_input.mp4"
        if not src.is_file():
            self.skipTest("test_input.mp4 missing")
        tools = find_tools()
        for style in ("E", "F", "A"):
            with tempfile.TemporaryDirectory() as d:
                ass, out = Path(d) / "a.ass", Path(d) / "o.mp4"
                captions.write_clip_captions(speech(), 0, 6.0, ass, style=style)
                render_vertical(tools.ffmpeg, src, out, 0.0, 6.0, captions=ass, layout="blur")
                self.assertTrue(out.is_file() and out.stat().st_size > 10_000)


class Widths(unittest.TestCase):
    def test_no_row_runs_off_the_frame(self):
        from quality import metrics
        long_words = [Word(i * 0.5, i * 0.5 + 0.45, w) for i, w in enumerate(
            "discipline is not restriction responsibility and extraordinary characteristics matter".split())]
        for style in ("E", "F", "A"):
            with tempfile.TemporaryDirectory() as d:
                f = Path(d) / "a.ass"
                captions.write_clip_captions(long_words, 0, 10.0, f, style=style)
                for ev in metrics.caption_events(f.read_text(encoding="utf-8")):
                    x0, _, x1, _ = ev["box"]
                    self.assertGreaterEqual(x0, 40, (style, ev["text"]))
                    self.assertLessEqual(x1, 1040, (style, ev["text"]))


if __name__ == "__main__":
    unittest.main()
