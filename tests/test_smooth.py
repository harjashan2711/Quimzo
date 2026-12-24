r"""Tests for the smooth-motion work: the subpixel render engine, eased punch-ins, the cut style, the smoothness check.

No network, no Gemini. Run:  .\.venv\Scripts\python.exe -m unittest discover -s tests
"""
import contextlib
import io
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "test_input.mp4"


def fake_framing(seconds=6.0, fps=30.0, shots=None, src=(1920, 1080), drift=True):
    from clipforge.framing import Framing, Shot
    n = int(seconds * fps)
    crop_w = (src[1] * 9 / 16) / src[0]
    fr = Framing(aspect=src[0] / src[1], crop_w=crop_w, fps=fps, src_w=src[0], src_h=src[1])
    fr.shots = shots or [Shot(0.0, seconds, "fill", "face")]
    fr.times = [i / fps for i in range(n)]
    # a slowly drifting centre and a slow zoom: exactly the kind of path that steps when it is rounded to pixels
    fr.offsets = [0.30 + (0.08 * i / n if drift else 0.0) for i in range(n)]
    fr.tops = [0.0] * n
    fr.heights = [1.0 - 0.06 * i / n for i in range(n)]
    for k, s in enumerate(fr.shots):
        if s.mode != "fill":
            for i in range(int(s.start * fps), min(n, int(s.end * fps))):
                fr.offsets[i] = None
    fr.debug = {"subjects": {}}
    return fr


class WindowMath(unittest.TestCase):
    def test_the_matrix_maps_the_window_exactly_with_fractional_positions(self):
        import cv2
        from clipforge import subpixel as sp
        h, w = 360, 640
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        img = (xx * 0.2 + yy * 0.1)[..., None].repeat(3, axis=2).astype(np.float32)      # a linear ramp: cubic is exact
        x0, y0, win_h = 101.37, 12.62, 301.9
        win_w = win_h * 9 / 16
        out = cv2.warpAffine(img, sp.window_matrix(x0, y0, win_w, win_h, 270, 480), (270, 480), flags=cv2.INTER_CUBIC,
                             borderMode=cv2.BORDER_REPLICATE)
        s = 270 / win_w
        for u, v in ((0, 0), (100, 200), (269, 479), (37, 411)):
            sx, sy = x0 + (u + 0.5) / s - 0.5, y0 + (v + 0.5) / s - 0.5
            self.assertAlmostEqual(float(out[v, u, 0]), sx * 0.2 + sy * 0.1, delta=0.05)

    def test_nothing_is_rounded(self):
        from clipforge import subpixel as sp
        fr = fake_framing()
        plan = sp.frame_plan(fr, 1920, 1080)
        self.assertTrue((plan["kind"] == 1).all())
        h = plan["h"]
        self.assertTrue(np.any(np.abs(h - np.round(h)) > 0.01))                  # sizes are fractions of a pixel
        self.assertTrue(np.any(np.abs(h / 2 - np.round(h / 2)) > 0.01))          # ... not multiples of 2
        self.assertTrue(np.any(np.abs(plan["x"] - np.round(plan["x"])) > 0.01))  # positions too
        self.assertTrue(np.all(np.diff(h) <= 1e-9))                              # the slow zoom is monotonic

    def test_kinds_for_fill_blur_and_split(self):
        from clipforge import subpixel as sp
        from clipforge.framing import Shot
        shots = [Shot(0.0, 2.0, "fill", "face"), Shot(2.0, 4.0, "blur", "no subject"),
                 Shot(4.0, 6.0, "split", "two people", 1.0, ((0.05, 0.1, 0.3, 0.6), (0.6, 0.2, 0.3, 0.6)))]
        plan = sp.frame_plan(fake_framing(shots=shots), 1920, 1080)
        self.assertEqual(set(plan["kind"][:60]), {1})
        self.assertEqual(set(plan["kind"][60:120]), {0})
        self.assertEqual(set(plan["kind"][120:180]), {2})
        self.assertEqual(len(plan["panels"]), 60)

    def test_centre_is_smoothed_inside_a_shot_but_not_across_a_cut(self):
        from clipforge import subpixel as sp
        from clipforge.framing import Shot
        fr = fake_framing(shots=[Shot(0.0, 3.0, "fill", "face"), Shot(3.0, 6.0, "fill", "face")], drift=False)
        for i in range(90, 180):
            fr.offsets[i] = 0.50                          # a hard change at the cut
        plan = sp.frame_plan(fr, 1920, 1080)
        step = abs(plan["x"][90] - plan["x"][89])
        self.assertGreater(step, 0.15 * 1920 * 0.9)       # the cut is still a cut (not smeared over frames)
        self.assertLess(abs(plan["x"][5] - plan["x"][4]), 0.1)


class Smoothness(unittest.TestCase):
    def test_exact_windows_are_smooth_and_whole_pixel_crops_are_not(self):
        from clipforge import subpixel as sp
        fr = fake_framing(seconds=8.0, fps=60.0)
        exact = sp.plan_smoothness(sp.frame_plan(fr, 1280, 720), fr)
        win = sp.ffmpeg_windows(fr, 1280, 720)
        old = sp.smoothness(win["x"], win["y"], win["h"], win["kind"], sp._shot_ids(fr, len(win["kind"])), 60.0)
        self.assertEqual(exact["sudden_jerks"], 0)
        self.assertLess(exact["max_shift_px"], 0.6)
        self.assertGreater(old["sudden_jerks"], 20)                     # the 2-pixel steps are found
        self.assertGreater(old["max_shift_px"], 2.0)
        self.assertGreater(old["max_zoom_jerk_pct"], exact["max_zoom_jerk_pct"] * 3)

    def test_shot_cuts_and_instant_punch_cuts_are_not_counted_as_jumps(self):
        from clipforge import subpixel as sp
        n = 60
        kind = np.ones(n, np.int8)
        h = np.full(n, 600.0)
        h[30:] = 600.0 / 1.08                                          # an instant cut to 108%
        x = np.full(n, 300.0)
        ids = np.zeros(n, int)
        r = sp.smoothness(x, np.zeros(n), h, kind, ids, 30.0)
        self.assertEqual(r["instant_punch_cuts"], 1)
        self.assertEqual(r["sudden_jerks"], 0)
        ids[30:] = 1                                                   # the same change at a real shot cut
        r = sp.smoothness(x, np.zeros(n), h, kind, ids, 30.0)
        self.assertEqual((r["instant_punch_cuts"], r["sudden_jerks"]), (0, 0))

    def test_a_single_frame_glitch_is_reported(self):
        from clipforge import subpixel as sp
        n = 60
        x = np.full(n, 300.0)
        x[30] += 4.0                                                  # one frame 4 source pixels off
        r = sp.smoothness(x, np.zeros(n), np.full(n, 600.0), np.ones(n, np.int8), np.zeros(n, int), 30.0)
        self.assertGreaterEqual(r["sudden_jerks"], 1)
        self.assertGreater(r["max_shift_jerk_px"], 5.0)


class Punches(unittest.TestCase):
    def fr(self, seconds=30.0, fps=60.0):
        return fake_framing(seconds=seconds, fps=fps, drift=False)

    def test_smooth_punch_is_eased_0_6_in_and_0_8_out(self):
        from clipforge import motion
        k = 10.0
        t0 = k - motion.PUNCH_LEAD
        self.assertEqual((motion.PUNCH_IN, motion.PUNCH_OUT), (0.6, 0.8))
        self.assertEqual(motion.smooth_shape(t0 - 0.01, k), 0.0)
        self.assertAlmostEqual(motion.smooth_shape(t0 + 0.6, k), 1.0, places=6)         # peak after 0.6 s
        self.assertEqual(motion.smooth_shape(t0 + 1.4, k), 0.0)                          # gone after 0.8 s more
        shape = [motion.smooth_shape(t0 + i / 120, k) for i in range(int(1.4 * 120) + 1)]
        steps = [abs(b - a) for a, b in zip(shape, shape[1:])]
        self.assertLess(max(steps), 0.03)                                                # no abrupt move at 120 samples/s
        self.assertAlmostEqual(motion.smooth_shape(t0 + 0.3, k), 0.5, delta=0.01)         # eased: half-way at the middle

    def test_smooth_zoom_never_jumps_and_stays_inside_the_limits(self):
        from clipforge import motion
        for mode, cap in (("subtle", 0.05), ("lively", 0.08)):
            fr = self.fr()
            keys = [3.0, 4.0, 10.0, 11.0, 17.0, 24.0]
            z, stats = motion.zoom_plan(fr, keys, mode, "smooth")
            self.assertEqual(stats["punch_times"], [3.0, 10.0, 17.0, 24.0])             # one every 6 s at most
            self.assertLessEqual(max(z), 1.0 + 0.04 + cap + 1e-6)
            step = max(abs(b - a) for a, b in zip(z, z[1:]))
            self.assertLess(step, 0.0035)                                                # per frame at 60 fps

    def test_slow_push_in_is_at_most_4_percent(self):
        from clipforge import motion
        for mode in ("subtle", "lively"):
            z, _ = motion.zoom_plan(self.fr(seconds=40.0), [], mode)
            self.assertLessEqual(max(z), 1.04 + 1e-9)
            self.assertGreater(max(z), 1.025)

    def test_cut_style_is_an_instant_cut_to_108_held_to_the_sentence_end(self):
        from clipforge import motion
        fr = self.fr()
        z, stats = motion.zoom_plan(fr, [5.0, 8.0, 20.0], "subtle", "cut", sentence_ends=[2.0, 9.5, 21.4, 28.0])
        self.assertEqual(stats["punch_times"], [5.0, 20.0])                               # 8.0 is within 6 s of 5.0
        zi = np.array(z)
        base = np.array(motion.push_curve(fr.times, [(0.0, 30.0)], motion.MODES["subtle"]))
        extra = zi - base
        i_on, i_hold, i_off = int(5.0 * 60), int(7.0 * 60), int(9.5 * 60)
        self.assertLess(extra[i_on - 1], 1e-6)
        self.assertGreater(extra[i_on], 0.075)                                            # instant: one frame later it is on
        self.assertAlmostEqual(extra[i_on], 0.08, delta=0.002)
        self.assertAlmostEqual(extra[i_hold], 0.08, delta=0.002)
        self.assertGreater(extra[i_off - 1], 0.075)                                       # held to the end of the sentence (9.5 s)
        self.assertLess(extra[i_off + 1], 1e-6)                                           # ... then instantly back
        self.assertAlmostEqual(extra[int(21.0 * 60)], 0.08, delta=0.002)
        self.assertLess(extra[int(21.6 * 60)], 1e-6)                                      # ends at 21.4

    def test_cut_style_without_a_sentence_end_holds_at_most_5_seconds(self):
        from clipforge import motion
        z, stats = motion.zoom_plan(self.fr(), [5.0], "subtle", "cut", sentence_ends=[])
        on = [i for i, v in enumerate(z) if v > 1.07]
        self.assertAlmostEqual((on[-1] - on[0]) / 60.0, motion.CUT_HOLD_MAX, delta=0.1)

    def test_face_limit_is_interpolated_so_it_cannot_step(self):
        from clipforge import motion
        subjects = {0: (0.5, 0.40, 0.60, 0.5, 0.35, 0.65), 30: (0.5, 0.46, 0.54, 0.5, 0.42, 0.58)}
        keys = sorted(subjects)
        mid = motion._entry_at(subjects, 15, keys)
        self.assertAlmostEqual(mid[1], 0.43, places=6)
        self.assertAlmostEqual(mid[5], 0.615, places=6)
        self.assertEqual(motion._entry_at({0: None, 30: subjects[30]}, 25, [0, 30]), subjects[30])

    def test_options(self):
        from clipforge import autoclip
        p = autoclip.build_parser()
        d = p.parse_args(["x.mp4"])
        self.assertEqual((d.punch_style, d.render_engine, d.render_fps), ("smooth", "opencv", 0.0))
        a = p.parse_args(["x.mp4", "--punch-style", "cut", "--render-engine", "ffmpeg", "--render-fps", "30"])
        self.assertEqual((a.punch_style, a.render_engine, a.render_fps), ("cut", "ffmpeg", 30.0))
        self.assertEqual(autoclip.sentence_end_times([SimpleNamespace(text="Hello.", end=2.0, start=1.0),
                                                      SimpleNamespace(text="there", end=3.0, start=2.1)], 0.5), [1.5])


@unittest.skipUnless(SRC.is_file(), "test_input.mp4 missing")
class Engine(unittest.TestCase):
    def render(self, shots=None, seconds=3.0, fps=25.0):
        from clipforge import subpixel as sp
        from clipforge.checks import find_tools
        self.tools = find_tools()
        fr = fake_framing(seconds=seconds, fps=fps, shots=shots, src=(1920, 1080))
        d = tempfile.mkdtemp()
        out = Path(d) / "o.mp4"
        with contextlib.redirect_stdout(io.StringIO()):
            stats = sp.render(self.tools.ffmpeg, SRC, out, 2.0, seconds, fr, 1.1, "", Path(d), None, "unsharp=5:5:0.35:5:5:0")
        return out, stats

    def probe(self, path):
        r = subprocess.run([self.tools.ffprobe, "-v", "error", "-show_entries", "stream=codec_type,width,height,duration",
                            "-of", "csv=p=0", str(path)], capture_output=True, text=True)
        return r.stdout.split()

    def test_renders_a_filled_clip_at_1080x1920_with_audio_and_the_right_length(self):
        out, stats = self.render()
        self.assertTrue(out.is_file())
        info = self.probe(out)
        self.assertTrue(any(l.startswith("video,1080,1920") for l in info), info)
        self.assertTrue(any(l.startswith("audio") for l in info), info)
        self.assertAlmostEqual(float(info[0].split(",")[-1]), 3.0, delta=0.15)
        self.assertEqual(stats["engine"], "opencv")
        self.assertAlmostEqual(stats["frames"], 75, delta=2)
        self.assertEqual(stats["smoothness"]["sudden_jerks"], 0)

    def test_blur_and_split_shots_still_work_in_the_same_clip(self):
        from clipforge.framing import Shot
        shots = [Shot(0.0, 1.0, "fill", "face"), Shot(1.0, 2.0, "blur", "no subject"),
                 Shot(2.0, 3.0, "split", "two people", 1.0, ((0.05, 0.1, 0.3, 0.6), (0.6, 0.2, 0.3, 0.6)))]
        out, stats = self.render(shots=shots)
        self.assertTrue(any(l.startswith("video,1080,1920") for l in self.probe(out)))
        self.assertAlmostEqual(stats["frames"], 75, delta=2)

    def test_the_old_engine_is_still_there_and_the_new_one_falls_back_to_it(self):
        from clipforge import renderer
        from clipforge.checks import find_tools
        tools = find_tools()
        with tempfile.TemporaryDirectory() as d:
            a, b, c = Path(d) / "a.mp4", Path(d) / "b.mp4", Path(d) / "c.mp4"
            for engine, out in (("opencv", a), ("ffmpeg", b)):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    renderer.render_vertical(tools.ffmpeg, SRC, out, 2.0, 3.0, layout="fill", engine=engine)
                self.assertTrue(out.is_file())
                self.assertEqual(renderer.LAST_RENDER["engine"], engine)
                self.assertIn("smoothness", renderer.LAST_RENDER)
            with mock.patch("clipforge.subpixel.render", side_effect=RuntimeError("boom")):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    renderer.render_vertical(tools.ffmpeg, SRC, c, 2.0, 3.0, layout="fill", engine="opencv")
            self.assertTrue(c.is_file())
            self.assertIn("using the FFmpeg crop engine", buf.getvalue())
            self.assertEqual(renderer.LAST_RENDER["engine"], "ffmpeg")

    def test_the_video_check_measures_a_rendered_clip(self):
        from quality import metrics
        out, _ = self.render()
        r = metrics.motion_smoothness(self.tools.ffmpeg, out)
        self.assertIsNotNone(r)
        self.assertGreaterEqual(r["frames"], 70)
        self.assertIn("max_shift_px", r)


if __name__ == "__main__":
    unittest.main()
