r"""Tests for the review fixes: benchmark input guard, hook title placement, blurred layout size, split screen.

No network, no Gemini. Run:  .\.venv\Scripts\python.exe -m unittest discover -s tests
"""
import importlib.util
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BACKUP = ROOT / "backups" / "clipforge-2026-11-07-before-quality"


class InputGuard(unittest.TestCase):
    def setUp(self):
        from clipforge.checks import find_tools
        self.tools = find_tools()

    def check(self, path):
        from quality import input_guard
        return input_guard.check(path, self.tools.ffmpeg, self.tools.ffprobe, 6.0)

    def make(self, folder, name, w, h, colour="blue", vf=None):
        out = Path(folder) / name
        cmd = [self.tools.ffmpeg, "-v", "error", "-y", "-f", "lavfi", "-i", f"color=c={colour}:s={w}x{h}:d=6:r=10"]
        if vf:
            cmd += ["-vf", vf]
        subprocess.run(cmd + ["-pix_fmt", "yuv420p", str(out)], check=True)
        return out

    def test_outputs_folder_and_siblings_are_refused(self):
        from quality import input_guard
        with tempfile.TemporaryDirectory() as d:
            clip = self.make(d, "plain.mp4", 320, 180)
            self.assertIsNone(self.check(clip))
            (Path(d) / "clips.json").write_text("{}")
            self.assertIn("clips.json", self.check(clip))
        self.assertTrue(input_guard._in_output_folder(ROOT / "outputs" / "x" / "a.mp4"))
        self.assertFalse(input_guard._in_output_folder(ROOT / "quality" / "videos" / "a.mp4"))

    def test_quimzo_style_name_at_1080x1920_is_refused_but_other_sizes_are_not(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertIn("Quimzo-style", self.check(self.make(d, "01_is-tiktok-food-worth-it.mp4", 1080, 1920)))
            self.assertIn("Quimzo-style",
                          self.check(self.make(d, "talk_1m00s-1m30s_vertical_captions.mp4", 1080, 1920)))
            self.assertIsNone(self.check(self.make(d, "01_is-tiktok-food-worth-it_wide.mp4", 640, 360)))
            self.assertIsNone(self.check(self.make(d, "holiday vlog.mp4", 1080, 1920)))

    def test_burned_in_caption_colours_are_refused(self):
        with tempfile.TemporaryDirectory() as d:
            talk = self.make(d, "talk.mp4", 540, 960, "0x303030", "drawbox=x=100:y=620:w=340:h=60:color=0x5FE6D4:t=fill")
            self.assertIn("burned-in captions", self.check(talk))
            self.assertIsNone(self.check(self.make(d, "scene.mp4", 540, 960, "0x303030")))

    def test_runner_skips_refused_files_and_never_copies(self):
        from unittest import mock
        from quality import run_benchmark as rb
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / "videos"
            folder.mkdir()
            self.make(folder, "01_is-tiktok-food-worth-it.mp4", 1080, 1920)
            before = sorted(p.name for p in folder.iterdir())
            with mock.patch.object(rb, "VIDEO_DIR", folder), mock.patch.object(rb, "RUNS_DIR", Path(d) / "runs"):
                self.assertEqual(rb.main([]), 1)
            self.assertEqual(sorted(p.name for p in folder.iterdir()), before)
            self.assertFalse((Path(d) / "runs").exists())          # it stopped before creating a run


class HookTitlePlacement(unittest.TestCase):
    def ass(self, d):
        from clipforge import captions
        from clipforge.captions import Word
        words = [Word(i * 0.5, i * 0.5 + 0.4, "w%d" % i) for i in range(8)]
        f = Path(d) / "a.ass"
        captions.write_clip_captions(words, 0, 8.0, f, hook_title="Nobody tells you this about food")
        return f

    def hook(self, f):
        return next(r for r in f.read_text(encoding="utf-8").splitlines() if ",Hook,hook," in r)

    def test_no_faces_or_a_clear_top_changes_nothing(self):
        from clipforge import captions
        with tempfile.TemporaryDirectory() as d:
            f = self.ass(d)
            before = f.read_text(encoding="utf-8")
            self.assertIsNone(captions.place_hook_title(f, []))
            self.assertIsNone(captions.place_hook_title(f, [(300, 900, 700, 1100)]))
            self.assertEqual(f.read_text(encoding="utf-8"), before)

    def test_face_in_the_usual_place_moves_the_title_clear_of_it(self):
        from clipforge import captions
        face = (300, 250, 700, 420)
        with tempfile.TemporaryDirectory() as d:
            f = self.ass(d)
            msg = captions.place_hook_title(f, [face])
            self.assertIn("moved", msg)
            row = self.hook(f)
            y = int(re.search(r"\\pos\(\d+,(\d+)\)", row).group(1))
            size = int(re.search(r"\\fs(\d+)", row).group(1))
            lines = row.split("}", 1)[1].split("\\N")
            top = y - captions.HOOK_PAD
            bottom = top + len(lines) * size + 2 * captions.HOOK_PAD
            head = captions._expand_head(face)
            self.assertTrue(bottom <= head[1] or top >= head[3], (top, bottom, head))
            self.assertLessEqual(bottom, captions.HOOK_LIMIT_Y)

    def test_small_bar_when_only_the_top_edge_is_free(self):
        from clipforge import captions
        with tempfile.TemporaryDirectory() as d:
            f = self.ass(d)
            msg = captions.place_hook_title(f, [(300, 500, 700, 800)])
            self.assertIn("small bar", msg)
            self.assertIn("pos(540,%d)" % captions.HOOK_BAR_Y, self.hook(f))
            self.assertNotIn("\\N", self.hook(f).split("}", 1)[1])          # one line

    def test_skipped_and_logged_when_no_clear_space(self):
        from clipforge import captions
        with tempfile.TemporaryDirectory() as d:
            f = self.ass(d)
            msg = captions.place_hook_title(f, [(100, 0, 980, 1200)])
            self.assertIn("skipped", msg)
            text = f.read_text(encoding="utf-8")
            self.assertNotIn(",Hook,hook,", text)
            self.assertIn("Dialogue: 0,", text)                              # the captions are still there

    def test_head_boxes_only_cover_the_first_seconds(self):
        from clipforge import renderer
        scan = {"aspect": 9 / 16, "samples": [{"t": 0.5, "faces": [(0.4, 0.2, 0.2, 0.1)], "text": []},
                                              {"t": 9.0, "faces": [(0.4, 0.2, 0.2, 0.1)], "text": []}]}
        self.assertEqual(len(renderer._head_boxes(scan, None, 1.0, 0.0, 3.0)), 1)
        self.assertEqual(renderer._head_boxes(None, None, 1.0, 0.0, 3.0), [])


@unittest.skipUnless(BACKUP.is_dir(), "backup missing")
class BlurredLayoutNeverSmaller(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("clipforge_old", BACKUP / "__init__.py",
                                                      submodule_search_locations=[str(BACKUP)])
        mod = importlib.util.module_from_spec(spec)
        sys.modules["clipforge_old"] = mod
        spec.loader.exec_module(mod)
        cls.old = importlib.import_module("clipforge_old.renderer")
        from clipforge import renderer
        cls.new = renderer

    def scans(self):
        rng = np.random.default_rng(3)
        out = [None, {"aspect": 16 / 9, "samples": []}]

        def boxes():
            return [tuple(float(v) for v in (rng.random() * 0.9, rng.random() * 0.9, 0.05 + rng.random() * 0.2,
                                             0.03 + rng.random() * 0.1)) for _ in range(int(rng.integers(0, 3)))]
        for aspect in (16 / 9, 4 / 3, 9 / 16, 1.0):
            for _ in range(40):
                out.append({"aspect": aspect,
                            "samples": [{"t": i * 0.5, "faces": boxes(), "text": boxes()} for i in range(4)]})
        return out

    def test_zoom_is_never_below_the_previous_version(self):
        for s in self.scans():
            self.assertGreaterEqual(self.new._blur_zoom(s), self.old._blur_zoom(s))
            self.assertGreaterEqual(self.new._blur_zoom(s), 1.0)

    def test_main_frame_geometry_is_identical_to_the_previous_version(self):
        strip = lambda g: g.replace(":flags=lanczos", "")  # noqa: E731
        for zoom in (1.0, 1.1):
            self.assertEqual(strip(self.new.blur_layout(zoom)), self.old.blur_layout(zoom))
            self.assertEqual(strip(self.new._filter(None, ",ass=x.ass", zoom)), self.old._filter(None, ",ass=x.ass", zoom))

    def test_low_res_sharpening_changes_no_sizes(self):
        low = self.new.blur_layout(1.1, low_res=True)
        self.assertEqual(low.replace(",unsharp=5:5:0.35:5:5:0", ""), self.new.blur_layout(1.1))


class SplitScreenIsStrict(unittest.TestCase):
    def samples(self, k=20, a=None, b=None, b_from=0, a_h=0.14, b_h=0.14):
        out = []
        for i in range(k):
            faces = [a or (0.12, 0.30, 0.07, a_h, 1.0)]
            if i >= b_from:
                faces.append(b or (0.80, 0.32, 0.07, b_h, 1.0))
            out.append({"i": i * 3, "t": i * 0.1, "faces": faces, "motion": None})
        return out

    def kind(self, ss):
        from clipforge import framing
        return framing._people(ss, 0.04, 16 / 9, 0.316, 4.0).kind

    def test_two_clear_people_all_shot_split(self):
        self.assertEqual(self.kind(self.samples()), "split")

    def test_second_person_missing_part_of_the_shot_is_single_crop(self):
        self.assertEqual(self.kind(self.samples(b_from=6)), "fill")        # present 70%: not "most" enough

    def test_tiny_faces_are_single_crop(self):
        self.assertNotEqual(self.kind(self.samples(a_h=0.05, b_h=0.05)), "split")

    def test_a_person_leaving_the_frame_is_single_crop(self):
        self.assertEqual(self.kind(self.samples(b=(0.955, 0.30, 0.07, 0.14, 1.0))), "fill")

    def test_a_person_who_wanders_is_single_crop(self):
        ss = self.samples()
        for i, s in enumerate(ss):
            s["faces"][1] = (0.45 if i % 2 else 0.88, 0.32, 0.07, 0.14, 1.0)
        self.assertNotEqual(self.kind(ss), "split")


if __name__ == "__main__":
    unittest.main()
