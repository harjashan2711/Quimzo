r"""Quality benchmark: no network, no real Gemini key, no Whisper (transcript and Gemini are faked).

Run:  .\.venv\Scripts\python.exe -m unittest discover -s tests -v
"""
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "test_input.mp4"


def words_20s(n=40):
    from clipforge.captions import Word
    out, t = [], 0.0
    for i in range(n):
        text = ("w%d" % i) + ("." if i % 8 == 7 else "")
        out.append(Word(round(t, 2), round(t + 0.5, 2), text))
        t += 0.5
    return out


class MetricsUnit(unittest.TestCase):
    def test_sentence_edges_and_strays(self):
        from quality import metrics
        w = words_20s()
        ok = metrics.sentence_checks(w, 0.0, 4.0)
        self.assertTrue(ok["starts_on_sentence"] and ok["ends_on_sentence"])
        self.assertEqual(ok["stray_start_words"] + ok["stray_end_words"], [])
        bad = metrics.sentence_checks(w, 2.0, 7.0)   # starts mid-sentence, ends mid-sentence
        self.assertFalse(bad["starts_on_sentence"])
        self.assertFalse(bad["ends_on_sentence"])
        self.assertEqual(bad["stray_start_words"], ["w4", "w5", "w6", "w7."])
        self.assertEqual(bad["stray_end_words"], ["w8", "w9", "w10", "w11", "w12", "w13"])

    def test_fillers(self):
        from clipforge.captions import Word
        from quality import metrics
        txt = "Um so like you know it was, uh, like good".split()
        w = [Word(i * 0.3, i * 0.3 + 0.2, t) for i, t in enumerate(txt)]
        c = metrics.filler_count(w, 0, 10)
        self.assertEqual((c["um_uh"], c["like"], c["you_know"]), (2, 2, 1))

    def test_caption_box_overlap(self):
        from quality import metrics
        ass = ("[Events]\nDialogue: 0,0:00:00.00,0:00:01.00,Caption,c0,0,0,0,,"
               r"{\pos(540,1290)\fs148}{\c&H1&}HELLO{\c&H2&} THERE\NYOU" + "\n")
        ev = metrics.caption_events(ass)
        self.assertEqual(len(ev), 1)
        self.assertEqual(ev[0]["lines"], 2)
        # a face whose mouth sits where the caption is -> overlap; a face high up -> none
        low = [{"t": 0.0, "faces": [(0.35, 0.60, 0.3, 0.2)]}, {"t": 0.5, "faces": [(0.35, 0.60, 0.3, 0.2)]}]
        high = [{"t": 0.0, "faces": [(0.35, 0.10, 0.3, 0.2)]}, {"t": 0.5, "faces": [(0.35, 0.10, 0.3, 0.2)]}]
        self.assertEqual(metrics.face_and_caption_overlap(low, ev)["caption_mouth_overlap"], 1.0)
        self.assertEqual(metrics.face_and_caption_overlap(high, ev)["caption_mouth_overlap"], 0.0)
        self.assertEqual(metrics.face_and_caption_overlap(high, ev)["face_share"], 1.0)

    def test_very_little_speech_is_skipped_with_a_reason(self):
        from clipforge.captions import Word
        from quality import run_benchmark as rb
        from types import SimpleNamespace
        from unittest import mock
        few = [Word(i * 5.0, i * 5.0 + 0.3, "w") for i in range(10)]          # 3 s of speech in a 60 s video
        tools = SimpleNamespace(ffprobe="x", ffmpeg="y")
        with mock.patch("clipforge.renderer.probe", return_value=(60.0, True)),                 mock.patch("clipforge.autoclip.transcript_for", return_value=(few, "en", True)):
            self.assertIn("very little speech", rb.very_little_speech(Path("a.mp4"), tools, None))
        lots = [Word(i * 0.5, i * 0.5 + 0.45, "w") for i in range(120)]       # 54 s of speech
        with mock.patch("clipforge.renderer.probe", return_value=(60.0, True)),                 mock.patch("clipforge.autoclip.transcript_for", return_value=(lots, "en", True)):
            self.assertIsNone(rb.very_little_speech(Path("a.mp4"), tools, None))

    def test_no_videos_stops_clearly(self):
        from quality import run_benchmark as rb
        with tempfile.TemporaryDirectory() as d, mock.patch.object(rb, "VIDEO_DIR", Path(d)):
            self.assertEqual(rb.main([]), 1)


@unittest.skipUnless(SRC.is_file(), "test_input.mp4 missing")
class EndToEnd(unittest.TestCase):
    def test_full_run_with_fake_gemini(self):
        from clipforge import autoclip
        from clipforge.captions import Word  # noqa: F401
        from quality import report, run_benchmark as rb
        words = words_20s(80)
        calls = {"n": 0}

        def fake_ask(key, model, prompt, budget=None, schema=None, models=None):
            calls["n"] += 1
            if schema is autoclip.PROOFREAD_SCHEMA:
                raise autoclip.ClipforgeError("proofreading down")   # must degrade gracefully
            return [{"start": 0.0, "end": 32.0, "title": "Fake clip", "hook": "hook", "reason": "r", "score": 80}], "fake-model"

        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            vids, runs, cache = d / "videos", d / "runs", d / "cache"
            vids.mkdir()
            import subprocess
            from clipforge.checks import find_tools
            subprocess.run([find_tools().ffmpeg, "-v", "error", "-y", "-stream_loop", "1", "-i", str(SRC), "-c", "copy",
                            str(vids / "t.mp4")], check=True)
            from clipforge.renderer import probe
            length, _ = probe(find_tools().ffprobe, vids / "t.mp4")
            autoclip.save_transcript(cache, autoclip.video_fingerprint(vids / "t.mp4", length, None), words, "en", length)
            orig_cache = autoclip.cache_dir_for
            try:
                with mock.patch.object(rb, "VIDEO_DIR", vids), mock.patch.object(rb, "RUNS_DIR", runs), \
                        mock.patch.object(rb, "CACHE_DIR", cache), \
                        mock.patch.object(autoclip, "ask_gemini", fake_ask), \
                        mock.patch.object(autoclip, "_candidate_models", lambda *a, **k: ["fake-model"]), \
                        mock.patch.object(autoclip, "load_api_key", lambda: ("fake", "test")), \
                        mock.patch.object(autoclip, "require_faster_whisper", create=True):
                    code = rb.main(["--layout", "blur"])
            finally:
                autoclip.cache_dir_for = orig_cache
            self.assertEqual(code, 0)
            run = next(runs.iterdir())
            res = json.loads((run / "results.json").read_text(encoding="utf-8"))
            v = res["videos"][0]
            self.assertTrue(v["ok"], v)
            self.assertEqual(v["gemini"]["selection_calls"], 1)
            self.assertLessEqual(v["gemini"]["followup_calls"], 1)
            m = v["clips"][0]
            self.assertEqual(m["rank"], 1)
            self.assertEqual(m["gemini_score"], 80)
            for key in ("sentences", "pacing", "faces", "captions", "audio", "video", "scores"):
                self.assertIn(key, m)
            self.assertIsNotNone(m["audio"]["lufs"])
            self.assertEqual(m["contact_sheet"], "01_fake-clip.sheet.jpg")
            self.assertEqual(m["captions"]["lines_over_two"], 0)
            self.assertFalse(m["captions"]["past_clip_end"])
            html = (run / "report.html").read_text(encoding="utf-8")
            self.assertIn("Weakest areas", html)
            self.assertIn("quimzo-ratings", html)
            self.assertIn("followup", html)
            # the local save endpoint
            import threading
            import urllib.request
            from http.server import ThreadingHTTPServer
            srv = ThreadingHTTPServer(("127.0.0.1", 0), report.make_handler(run))
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            base = "http://127.0.0.1:%d" % srv.server_address[1]
            body = json.dumps({"ratings": {"t/x.mp4": {"overall": 7, "hook": 4, "note": "ok"}}}).encode()
            req = urllib.request.Request(base + "/api/ratings", data=body, method="POST",
                                         headers={"Content-Type": "application/json"})
            self.assertEqual(urllib.request.urlopen(req).status, 200)
            got = json.loads(urllib.request.urlopen(base + "/api/ratings").read())
            self.assertEqual(got["ratings"]["t/x.mp4"]["overall"], 7)
            self.assertEqual(json.loads((run / "ratings.json").read_text())["ratings"]["t/x.mp4"]["note"], "ok")
            self.assertEqual(urllib.request.urlopen(base + "/").status, 200)
            srv.shutdown(); srv.server_close()


if __name__ == "__main__":
    unittest.main()
