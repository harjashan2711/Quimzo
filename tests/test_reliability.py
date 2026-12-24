"""Focused tests for the Gemini retry logic, transcript reuse and plain-language failures.

No network, no real Gemini key, no ffmpeg or Whisper: everything external is mocked.
Run:  .\\.venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""

import io
import json
import re
import tempfile
import threading
import unittest
import urllib.error
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from clipforge import ClipforgeError, autoclip
from clipforge.captions import Word
from clipforge.web import jobs as webjobs

FAKE_KEY = "AIzaTESTKEY0123456789abcdefghijklmnop"
OK_JSON = {"candidates": [{"content": {"parts": [{"text": "[]"}]}}]}


def http_error(code, message="boom"):
    body = io.BytesIO(json.dumps({"error": {"message": message}}).encode())
    return urllib.error.HTTPError("https://example.invalid/x", code, message, {}, body)


M1, M2, M3 = "gemini-3.6-flash", "gemini-3.5-flash-lite", "gemini-3.8-flash"  # the preferred order
TIMEOUT = "timeout"


def model_list(*names):
    return {"models": [{"name": f"models/{n}", "supportedGenerationMethods": ["generateContent"]} for n in names]}


class Clock:
    """A fake clock: sleeping and slow requests advance it, so the time cap can be tested instantly."""

    def __init__(self):
        self.t = 0.0
        self.sleeps = 0

    def __call__(self):
        return self.t

    def sleep(self, seconds):
        self.sleeps += 1
        self.t += seconds


class FakeApi:
    """Replaces autoclip._http_json.

    `script` maps a model name to a list of outcomes (popped one per call): a dict is an answer, an
    Exception is raised, TIMEOUT burns the whole timeout and raises TimeoutError. Models missing from the
    script get an HTTP 503. `listing` is what GET /models returns (or an Exception to raise).
    """

    def __init__(self, clock, script, listing):
        self.clock, self.script, self.listing = clock, {k: list(v) for k, v in script.items()}, listing
        self.models, self.timeouts, self.urls = [], [], []

    def __call__(self, req, timeout=180):
        self.urls.append(req.full_url)
        if "/models?" in req.full_url:
            if isinstance(self.listing, Exception):
                raise self.listing
            return self.listing
        name = req.full_url.split("/models/")[1].split(":")[0]
        self.models.append(name)
        self.timeouts.append(timeout)
        outcomes = self.script.get(name)
        out = outcomes.pop(0) if outcomes else http_error(503)
        if out == TIMEOUT:
            self.clock.t += timeout
            raise TimeoutError("The read operation timed out")
        self.clock.t += 2  # a normal request takes a moment
        if isinstance(out, Exception):
            raise out
        return out


def ask(script, listing=None, override=None, prompt="the timestamped transcript"):
    clock, buf = Clock(), io.StringIO()
    listing = model_list(M1, M2, M3) if listing is None else listing
    api = FakeApi(clock, script, listing)
    with mock.patch.object(autoclip, "_http_json", api), \
         mock.patch.object(autoclip, "_sleep", clock.sleep), \
         mock.patch.object(autoclip, "_clock", clock), \
         redirect_stdout(buf):
        try:
            result, err = autoclip.ask_gemini(FAKE_KEY, override, prompt), None
        except ClipforgeError as e:
            result, err = None, e
    return result, err, api, clock, buf.getvalue()


class GeminiModels(unittest.TestCase):
    def test_preferred_order_and_the_first_model_succeeds(self):
        result, err, api, clock, log = ask({M1: [OK_JSON]})
        self.assertIsNone(err)
        self.assertEqual(result, ([], M1))
        self.assertEqual(api.models, [M1])
        self.assertIn(f"Models to try, in order: {M1}, {M2}, {M3}", log)
        self.assertIn(f"Model used: '{M1}'", log)
        self.assertEqual(api.timeouts, [75])  # request timeout is 75 s, not 180

    def test_timeout_moves_to_the_next_model_without_blaming_the_internet(self):
        result, err, api, clock, log = ask({M1: [TIMEOUT], M2: [OK_JSON]})
        self.assertIsNone(err)
        self.assertEqual(result[1], M2)
        self.assertEqual(api.models, [M1, M2])  # no second try on the model that timed out
        self.assertIn(f"'{M1}' timed out after 75s", log)
        self.assertIn(f"Switching to '{M2}'", log)
        self.assertNotIn("internet", log.lower())

    def test_repeated_503_retries_with_jitter_then_switches(self):
        result, err, api, clock, log = ask({M1: [http_error(503)] * 3, M2: [OK_JSON]})
        self.assertIsNone(err)
        self.assertEqual(result[1], M2)
        self.assertEqual(api.models, [M1, M1, M1, M2])
        self.assertIn(f"Switching to '{M2}'", log)
        waits = [float(w) for w in re.findall(r"retrying in ([\d.]+)s", log)]
        self.assertEqual(len(waits), 2)
        for wait, base in zip(waits, (10, 20)):
            self.assertTrue(base * 0.75 <= wait <= base * 1.25, (wait, base))

    def test_persistent_429_and_500_also_switch(self):
        for code in (429, 500):
            result, err, api, clock, log = ask({M1: [http_error(code)] * 3, M2: [OK_JSON]})
            self.assertEqual(result[1], M2)

    def test_all_models_timing_out_stays_inside_the_cap(self):
        result, err, api, clock, log = ask({M1: [TIMEOUT], M2: [TIMEOUT], M3: [TIMEOUT]})
        self.assertIsNone(result)
        self.assertIn("Gemini is busy", err.message)
        self.assertLessEqual(clock.t, autoclip.TOTAL_BUDGET)
        self.assertEqual(api.models, [M1, M2, M3])

    def test_all_models_returning_503_stays_inside_the_cap_including_backoff(self):
        for seed in range(30):  # jitter is random: the cap must hold for any draw
            with mock.patch.object(autoclip.random, "uniform", return_value=1.25):
                result, err, api, clock, log = ask({})  # every model answers 503
            self.assertIn("Gemini is busy", err.message)
            self.assertLessEqual(clock.t, autoclip.TOTAL_BUDGET, log)
            break
        # worst case mixing slow timeouts and long backoff
        result, err, api, clock, log = ask({M1: [http_error(503), http_error(503), TIMEOUT],
                                            M2: [TIMEOUT], M3: [http_error(503)] * 3})
        self.assertLessEqual(clock.t, autoclip.TOTAL_BUDGET)

    def test_time_cap_stops_before_trying_everything(self):
        with mock.patch.object(autoclip, "TOTAL_BUDGET", 100):
            result, err, api, clock, log = ask({M1: [TIMEOUT], M2: [TIMEOUT], M3: [TIMEOUT]})
        self.assertLessEqual(clock.t, 100)
        self.assertIn("time limit", err.message)
        self.assertIn("Gemini is busy", err.message)

    def test_gemini_model_override_goes_first(self):
        result, err, api, clock, log = ask({"gemini-2.5-flash": [OK_JSON]}, override="gemini-2.5-flash")
        self.assertEqual(result[1], "gemini-2.5-flash")
        self.assertEqual(api.models, ["gemini-2.5-flash"])
        # and if the override isn't usable, the preferred order still rescues the job
        result, err, api, clock, log = ask({"gemini-2.5-flash": [http_error(404)], M1: [OK_JSON]},
                                           override="gemini-2.5-flash")
        self.assertEqual(api.models, ["gemini-2.5-flash", M1])

    def test_env_var_feeds_the_parser_default(self):
        with mock.patch.dict("os.environ", {"GEMINI_MODEL": "my-model"}):
            self.assertEqual(autoclip.build_parser().parse_args(["x"]).model, "my-model")
        with mock.patch.dict("os.environ", {}, clear=False):
            os_env = __import__("os").environ
            os_env.pop("GEMINI_MODEL", None)
            self.assertIsNone(autoclip.build_parser().parse_args(["x"]).model)

    def test_key_errors_stop_immediately(self):
        for code in (400, 401, 403):
            result, err, api, clock, log = ask({M1: [http_error(code, f"API key not valid {FAKE_KEY}")]})
            self.assertIn("rejected the API key", err.message)
            self.assertEqual(api.models, [M1])  # one request, no retry, no other model
            self.assertEqual(clock.sleeps, 0)
            self.assertNotIn(FAKE_KEY, err.message + (err.hint or "") + log)

    def test_other_400_is_not_retried(self):
        result, err, api, clock, log = ask({M1: [http_error(400, "bad schema")]})
        self.assertIn("HTTP 400", err.message)
        self.assertEqual(api.models, [M1])

    def test_models_the_key_cannot_use_are_skipped(self):
        result, err, api, clock, log = ask({M2: [OK_JSON]}, listing=model_list(M2, M3))
        self.assertEqual(api.models, [M2])
        self.assertIn(f"Models to try, in order: {M2}, {M3}", log)

    def test_unusable_preferred_list_falls_back_to_other_stable_flash_models(self):
        result, err, api, clock, log = ask({"gemini-4.0-flash": [OK_JSON]},
                                           listing=model_list("gemini-4.0-flash", "gemini-2.0-flash"))
        self.assertEqual(api.models, ["gemini-4.0-flash"])

    def test_malformed_model_list_still_tries_the_preferred_order(self):
        bad = [{"models": "nope"}, {"models": [1, "a", None, {"name": 5}, {"name": "x"}]}, [], {}, "text",
               {"models": []}, OSError("no network"), ValueError("not json")]
        for listing in bad:
            result, err, api, clock, log = ask({M1: [TIMEOUT], M2: [OK_JSON]}, listing=listing)
            self.assertIsNone(err, listing)
            self.assertEqual(api.models, [M1, M2], listing)
            self.assertIn(f"Models to try, in order: {M1}, {M2}, {M3}", log)

    def test_model_matching_keeps_stable_flash_and_flash_lite_only(self):
        names = [M3, M1, M2, f"{M1}-preview", f"{M1}-live", "gemini-3.8-flash-image", "gemini-3.8-flash-tts",
                 "gemini-2.0-flash-001", "gemini-3.5-flash-lite-preview-06-17", "gemini-3.8-pro", "embedding-001"]
        listing = model_list(*names)
        listing["models"].append({"name": "models/gemini-9-flash", "supportedGenerationMethods": ["embedContent"]})
        with mock.patch.object(autoclip, "_http_json", return_value=listing):
            self.assertEqual(autoclip._list_flash_models(FAKE_KEY), [M3, M1, M2])  # newest first (3.8, 3.6, 3.5-lite), stable only

    def test_preferred_order_is_the_reliable_one(self):
        self.assertEqual(autoclip.PREFERRED_MODELS, ["gemini-3.6-flash", "gemini-3.5-flash-lite", "gemini-3.8-flash"])
        self.assertEqual(autoclip.DEFAULT_MODEL, "gemini-3.6-flash")
        listing = model_list(M3, M1, M2)          # the key can use all three, listed newest first
        with mock.patch.object(autoclip, "_http_json", return_value=listing):
            self.assertEqual(autoclip._candidate_models(FAKE_KEY, None, 5), [M1, M2, M3])
            # a manual override goes first and the rest keep the normal order
            self.assertEqual(autoclip._candidate_models(FAKE_KEY, "gemini-3.5-flash-lite", 5), [M2, M1, M3])

    def test_benchmark_does_not_pin_a_single_model(self):
        import inspect
        from quality import run_benchmark
        src = inspect.getsource(run_benchmark.GeminiLimiter)
        self.assertNotIn("[:1]", src)
        with mock.patch.dict("os.environ", {"GEMINI_MODEL": ""}):
            self.assertIsNone(run_benchmark.build_parser().parse_args([]).model)   # only GEMINI_MODEL can override

    def test_logs_never_contain_the_key_or_the_prompt(self):
        secret_prompt = "SECRET TRANSCRIPT WORDS 12345"
        for script in ({M1: [http_error(503, f"overloaded {FAKE_KEY}")] * 3, M2: [TIMEOUT], M3: [OK_JSON]},
                       {M1: [http_error(403, f"key {FAKE_KEY} blocked")]},
                       {}):
            result, err, api, clock, log = ask(script, prompt=secret_prompt)
            text = log + (err.message + (err.hint or "") if err else "")
            self.assertNotIn(FAKE_KEY, text)
            self.assertNotIn("SECRET TRANSCRIPT", text)
            self.assertFalse(any(FAKE_KEY in u for u in api.urls))  # key is in a header, never a URL

    def test_a_connection_that_never_worked_still_says_check_the_internet(self):
        result, err, api, clock, log = ask({}, listing=OSError("offline"))  # every model: 503 -> busy, not offline
        self.assertIn("Gemini is busy", err.message)

        class Offline(FakeApi):
            def __call__(self, req, timeout=180):
                if "/models?" in req.full_url:
                    raise OSError("offline")
                raise urllib.error.URLError(OSError("getaddrinfo failed"))

        clock, buf = Clock(), io.StringIO()
        with mock.patch.object(autoclip, "_http_json", Offline(clock, {}, None)), \
             mock.patch.object(autoclip, "_sleep", clock.sleep), mock.patch.object(autoclip, "_clock", clock), \
             redirect_stdout(buf), self.assertRaises(ClipforgeError) as cm:
            autoclip.ask_gemini(FAKE_KEY, None, "p")
        self.assertIn("Couldn't reach the Gemini API", cm.exception.message)


class TranscriptReuse(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.video = self.tmp / "v.mp4"
        self.video.write_bytes(b"x" * 3_000_000)
        self.cache = self.tmp / ".clipforge_web" / "cache"
        self.words = [Word(0.0, 0.5, "hello"), Word(0.5, 1.0, "world")]

    def run_step(self, language=None, transcribe=None):
        transcribe = transcribe or mock.Mock(return_value=(self.words, "en"))
        extract = mock.Mock(return_value=True)
        buf = io.StringIO()
        with mock.patch("clipforge.captions.extract_audio", extract), \
             mock.patch("clipforge.captions.transcribe", transcribe), redirect_stdout(buf):
            out = autoclip.transcript_for(self.video, 90.0, language, "ffmpeg", self.tmp, self.cache)
        return out, transcribe, buf.getvalue()

    def test_retry_after_busy_gemini_reuses_the_saved_transcript(self):
        (words, lang, reused), t1, log1 = self.run_step()
        self.assertFalse(reused)
        self.assertEqual(t1.call_count, 1)
        self.assertIn("Transcript saved on this computer", log1)
        # Gemini is busy -> the job fails after the transcript was saved. The retry:
        never = mock.Mock(side_effect=AssertionError("transcription must be skipped"))
        (words2, lang2, reused2), t2, log2 = self.run_step(transcribe=never)
        self.assertTrue(reused2)
        self.assertEqual(t2.call_count, 0)
        self.assertEqual([(w.start, w.end, w.text) for w in words2], [(0.0, 0.5, "hello"), (0.5, 1.0, "world")])
        self.assertEqual(lang2, "en")
        self.assertIn("Reusing the saved transcript", log2)

    def test_corrupted_cache_is_ignored_and_transcribed_again(self):
        self.run_step()
        (f,) = self.cache.glob("transcript-*.json")
        key = f.stem.split("-", 1)[1]
        for junk in ("{not json", json.dumps({"version": 1, "key": "other", "words": []}),
                     json.dumps({"version": 1, "key": key, "words": [["a", "b", "c"]]})):
            f.write_text(junk, encoding="utf-8")
            (words, lang, reused), t, log = self.run_step()
            self.assertFalse(reused)
            self.assertEqual(t.call_count, 1)
            self.assertIn("couldn't be read", log)
            self.assertEqual(len(words), 2)
            self.assertEqual(len(json.loads(f.read_text(encoding="utf-8"))["words"]), 2)  # healed

    def test_key_depends_on_language_and_content(self):
        a = autoclip.video_fingerprint(self.video, 90.0, "en")
        self.assertNotEqual(a, autoclip.video_fingerprint(self.video, 90.0, None))
        self.assertNotEqual(a, autoclip.video_fingerprint(self.video, 91.0, "en"))
        other = self.tmp / "copy.mp4"
        other.write_bytes(self.video.read_bytes())  # same bytes, other path and timestamp -> same key
        self.assertEqual(a, autoclip.video_fingerprint(other, 90.0, "en"))
        other.write_bytes(b"y" * 3_000_000)
        self.assertNotEqual(a, autoclip.video_fingerprint(other, 90.0, "en"))

    def test_unwritable_cache_never_claims_the_transcript_is_saved(self):
        self.cache = self.tmp / "blocked"
        self.cache.write_text("a file, not a folder")  # mkdir will fail
        (_, _, reused), _, log = self.run_step()
        self.assertFalse(reused)
        self.assertNotIn("Transcript saved", log)

    def test_same_video_downloaded_again_reuses_the_transcript_by_id(self):
        self.run_step_id("abc123XYZ_-", self.video, 90.0)
        redo = self.tmp / "again.mp4"
        redo.write_bytes(b"z" * 3_100_000)  # a fresh download: different bytes and size, same video id
        never = mock.Mock(side_effect=AssertionError("transcription must be skipped"))
        (words, lang, reused), t, log = self.run_step_id("abc123XYZ_-", redo, 90.4, transcribe=never)
        self.assertTrue(reused)
        self.assertIn("Reusing the saved transcript", log)

    def test_id_key_needs_the_same_length_and_language(self):
        self.run_step_id("abc123XYZ_-", self.video, 90.0)
        redo = self.tmp / "again.mp4"
        redo.write_bytes(b"z" * 3_100_000)
        (_, _, reused), t, _ = self.run_step_id("abc123XYZ_-", redo, 140.0)  # a different video behind the id
        self.assertFalse(reused)
        self.assertEqual(t.call_count, 1)
        (_, _, reused), t, _ = self.run_step_id("abc123XYZ_-", redo, 90.0, language="de")
        self.assertFalse(reused)
        (_, _, reused), t, _ = self.run_step_id("OTHERid_123", redo, 90.0)
        self.assertFalse(reused)

    def run_step_id(self, source_id, video, length, language=None, transcribe=None):
        transcribe = transcribe or mock.Mock(return_value=(self.words, "en"))
        buf = io.StringIO()
        with mock.patch("clipforge.captions.extract_audio", mock.Mock(return_value=True)),              mock.patch("clipforge.captions.transcribe", transcribe), redirect_stdout(buf):
            out = autoclip.transcript_for(video, length, language, "ffmpeg", self.tmp, self.cache, source_id=source_id)
        return out, transcribe, buf.getvalue()

    def test_cache_holds_no_key_title_or_path(self):
        self.run_step()
        (f,) = self.cache.glob("transcript-*.json")
        text = f.read_text(encoding="utf-8")
        self.assertNotIn(str(self.tmp), text)
        self.assertNotIn("v.mp4", text)


class PlainFailures(unittest.TestCase):
    def job(self, message, hint=None, stage_label=None, saved=False):
        plan = ["Check setup", "Download", "Transcribe", "Ask Gemini", "Pick clips", "Render"]
        index = plan.index(stage_label) + 1 if stage_label else 4
        return {"error": {"message": message, "hint": hint}, "plan": plan,
                "stage": {"index": index, "total": 6, "label": "x"}, "transcript_saved": saved}

    def test_busy_says_saved_only_when_it_really_was(self):
        busy = "Gemini is busy or unavailable (HTTP 503) and didn't recover after several tries: x"
        self.assertEqual(webjobs.friendly_error(self.job(busy, saved=True))["friendly"],
                         "Gemini is busy right now. Your transcript is saved. Try again in a few minutes.")
        self.assertEqual(webjobs.friendly_error(self.job(busy, saved=False))["friendly"],
                         "Gemini is busy right now. Try again in a few minutes.")

    def test_new_busy_message_is_recognised(self):
        msg = "Gemini is busy or unavailable and didn't recover after trying 3 model(s) (m: timeout)."
        self.assertEqual(webjobs.friendly_error(self.job(msg, saved=True))["kind"], "busy")

    def test_other_messages(self):
        cases = [
            (self.job("yt-dlp could not download this URL.", stage_label="Download"),
             "This video couldn't be downloaded. Check that the link works, or choose a file."),
            (self.job("Gemini rejected the API key (HTTP 400): API key not valid"),
             "Gemini didn't accept the key. Check GEMINI_API_KEY in your .env file."),
            (self.job("This video has no audio track, so it can't be transcribed.", stage_label="Transcribe"),
             "This video has no speech to transcribe. Choose a video with clear speech."),
            (self.job("No speech was detected in this video, so there's nothing to choose clips from.",
                      stage_label="Transcribe"),
             "This video has no speech to transcribe. Choose a video with clear speech."),
        ]
        for job, text in cases:
            self.assertEqual(webjobs.friendly_error(job)["friendly"], text)

    def test_unknown_errors_stay_raw(self):
        self.assertEqual(webjobs.friendly_error(self.job("Something odd happened", stage_label="Render")), {})

    def test_public_job_keeps_raw_text_and_adds_the_friendly_one(self):
        job = {**self.job("Gemini is busy or unavailable (HTTP 503) and didn't recover", saved=True),
               "log": ["Error: raw text"], "clips": [], "status": "error", "contact": None}
        pub = webjobs.JobManager.public(job)
        self.assertIn("HTTP 503", pub["error"]["message"])
        self.assertEqual(pub["error"]["kind"], "busy")
        self.assertIn("transcript is saved", pub["error"]["friendly"])


class NoKeyInJobData(unittest.TestCase):
    def test_a_key_in_process_output_never_reaches_the_log_or_saved_jobs(self):
        with tempfile.TemporaryDirectory() as d:
            with mock.patch.object(webjobs.threading.Thread, "start"):  # no worker: nothing may really run
                mgr = webjobs.JobManager(Path(d))
            job = {"id": "abc123", "plan": [], "log": [], "error": None, "percent": 0.0, "created": 1.0,
                   "mode": "auto", "params": {"clips": 3}, "status": "running", "clips": []}
            mgr.jobs[job["id"]] = job
            parser = webjobs._OutputParser(job, threading.RLock())
            parser.feed(f"[4/6] Asking Gemini\nrequest failed for {FAKE_KEY} here\nError: bad key {FAKE_KEY}\n")
            mgr._save()
            saved = (Path(d) / ".clipforge_web" / "jobs.json").read_text(encoding="utf-8")
            self.assertNotIn(FAKE_KEY, saved)
            self.assertIn("[key hidden]", saved)


if __name__ == "__main__":
    unittest.main()
