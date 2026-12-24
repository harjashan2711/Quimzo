"""Tests for moment selection: candidate counts, sentence-based boundaries, extension, follow-up request.

Every Gemini answer is mocked. No network, no key. Run:
    .\\.venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""

import io
import json
import re
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from clipforge import ClipforgeError, autoclip
from clipforge.captions import Word

ROOT = Path(__file__).resolve().parent.parent


def make_words(sentences, gap=0.4, start=0.0):
    """sentences: list of (text, seconds). Words are spread evenly over each sentence."""
    words, t = [], start
    for item in sentences:
        text, seconds = item[0], item[1]
        pause = item[2] if len(item) > 2 else gap
        parts = text.split()
        step = seconds / len(parts)
        for i, p in enumerate(parts):
            words.append(Word(round(t + i * step, 3), round(t + (i + 1) * step - 0.02, 3), p))
        t += seconds + pause
    return words


def filler(n_words, tag="x"):
    return " ".join(f"{tag}{i}" for i in range(n_words - 1)) + " end."


def paragraphs(n, per=3, sentence_seconds=8.0, intro=None):
    """n paragraphs of `per` sentences; returns (words, [(start, end) of each paragraph])."""
    sents, spans = [], []
    for p in range(n):
        for k in range(per):
            text = filler(14, f"p{p}s{k}_")
            if p == 0 and k == 0 and intro:
                text = intro
            sents.append((text, sentence_seconds, 1.5 if k == per - 1 else 0.4))  # a real pause between paragraphs
    words = make_words(sents)
    sentences = autoclip.split_sentences(words)
    for p in range(n):
        spans.append((sentences[p * per].start, sentences[p * per + per - 1].end))
    return words, spans


def raw_item(start, end, score=70, title="Moment"):
    return {"start": start, "end": end, "title": title, "hook": "h", "reason": "r", "score": score}


class Sentences(unittest.TestCase):
    def test_prompt_lines_are_whole_sentences_with_exact_times(self):
        words = make_words([("Right.", 1.0), ("This is the first complete idea about sleep.", 4.0),
                            ("And here is the payoff you wanted to hear.", 4.0)])
        lines = autoclip.transcript_lines(words)
        self.assertEqual(len(lines), 2)  # the one-word "Right." joined the sentence after it
        self.assertTrue(lines[0][2].startswith("Right. This is"))
        self.assertAlmostEqual(lines[0][0], words[0].start)
        self.assertAlmostEqual(lines[1][1], words[-1].end)
        prompt = autoclip.build_prompt(lines, 6, 30.0)
        self.assertIn("[0.00-", prompt)  # two-decimal timestamps

    def test_abbreviations_do_not_split_sentences(self):
        words = make_words([("Dr. Smith said hello to everyone there today.", 5.0)])
        self.assertEqual(len(autoclip.split_sentences(words)), 1)

    def test_prompt_rules(self):
        prompt = autoclip.build_prompt([(0.0, 5.0, "A sentence.")], 15, 600.0)
        for needle in ("up to 15 candidate", "complete payoff or conclusion", "makes sense on its own",
                       "does NOT start with a greeting", "depends on earlier context",
                       "does NOT end by introducing the next topic", "85+ is reserved"):
            self.assertIn(needle, prompt)
        self.assertNotIn("do not return any moment that overlaps", autoclip.build_prompt([], 3, 10).lower())
        self.assertIn("overlaps them", autoclip.build_prompt([], 3, 10.0, exclude=[(10.0, 40.0)]))
        self.assertIn("10-40s", autoclip.build_prompt([], 3, 10.0, exclude=[(10.0, 40.0)]))


class Selection(unittest.TestCase):
    def test_fifteen_candidates_can_produce_five_strong_clips(self):
        words, spans = paragraphs(20, per=3, sentence_seconds=8.0)  # 20 paragraphs of ~24 s
        total = words[-1].end + 1
        scores = [92, 88, 81, 77, 74, 71, 66, 63, 60, 58, 55, 52, 50, 48, 46]
        raw = [raw_item(a, b, s, f"Pick {i}") for i, ((a, b), s) in enumerate(zip(spans[:15], scores))]
        moments, rejected = autoclip.select_moments(raw, words, total, 5)
        self.assertEqual(len(moments), 5)
        self.assertEqual([m.score for m in moments], [92, 88, 81, 77, 74])  # best first
        for a, b in zip(moments, moments[1:]):
            self.assertFalse(a.start < b.end and b.start < a.end)  # no overlaps
        for m in moments:
            self.assertTrue(autoclip.MIN_CLIP <= m.duration <= autoclip.MAX_CLIP)
            self.assertTrue(0 <= m.start < m.end <= total)

    def test_candidate_counts_are_three_times_the_request_capped_at_fifteen(self):
        words, spans = paragraphs(6)
        for clips, expected in ((1, 3), (3, 9), (5, 15), (10, 15)):
            prompts = []

            def fake_ask(key, model, prompt, budget=None):
                prompts.append(prompt)
                return [], "gemini-3.8-flash"

            with mock.patch.object(autoclip, "ask_gemini", fake_ask), redirect_stdout(io.StringIO()):
                autoclip.pick_moments("k", None, words, autoclip.transcript_lines(words), words[-1].end, clips)
            self.assertTrue(f"Return up to {expected} candidate" in prompts[0], clips)

    def test_19_4_seconds_is_extended_to_a_sentence_boundary(self):
        words = make_words([(filler(10, "a"), 6.0), (filler(10, "b"), 6.0), (filler(10, "c"), 6.62),
                            (filler(10, "d"), 5.0), (filler(10, "e"), 5.0)])
        sents = autoclip.split_sentences(words)
        a, b = sents[0].start, sents[2].end
        self.assertAlmostEqual(b - a, 19.4, delta=0.1)
        moments, rejected = autoclip.select_moments([raw_item(a, b)], words, words[-1].end + 1, 1)
        self.assertEqual(len(moments), 1, rejected)
        m = moments[0]
        self.assertGreaterEqual(m.duration, autoclip.MIN_CLIP)
        self.assertLessEqual(m.duration, autoclip.MAX_CLIP)
        self.assertIn("extended", m.note)
        # it now ends at a sentence end (plus the small tail), never in the middle of one
        ends = [s.end for s in sents]
        self.assertTrue(any(0 <= m.end - e <= 0.4 for e in ends), (m.end, ends))

    def test_a_short_clip_that_cannot_be_extended_is_rejected(self):
        words = make_words([(filler(10, "a"), 8.0), (filler(10, "b"), 8.0)])  # whole video is 16.4 s
        sents = autoclip.split_sentences(words)
        moments, rejected = autoclip.select_moments([raw_item(sents[0].start, sents[1].end)], words, 17.0, 1)
        self.assertEqual(moments, [])
        self.assertTrue(any("can't be extended" in r or "only" in r for r in rejected), rejected)

    def test_stray_word_from_the_next_sentence_is_removed(self):
        words = make_words([(filler(12, "a"), 10.0), (filler(12, "b"), 10.0), (filler(12, "c"), 10.0)])
        sents = autoclip.split_sentences(words)
        stray_end = words[sents[2].first].end  # Gemini's end includes the first word of sentence 3
        moments, rejected = autoclip.select_moments([raw_item(sents[0].start, stray_end)], words, 40.0, 1)
        self.assertEqual(len(moments), 1, rejected)
        m = moments[0]
        self.assertLessEqual(m.end, sents[1].end + 0.4)       # ends with sentence 2
        self.assertLess(m.end, words[sents[2].first].start)    # the stray word is gone
        self.assertIn("stray", m.note)

    def test_start_is_snapped_to_a_sentence_start(self):
        words = make_words([(filler(12, "a"), 10.0), (filler(12, "b"), 10.0), (filler(12, "c"), 10.0)])
        sents = autoclip.split_sentences(words)
        mid = sents[0].start + 7.0  # in the tail of sentence 1: the nearer start is sentence 2
        moments, _ = autoclip.select_moments([raw_item(mid, sents[2].end)], words, 40.0, 1)
        self.assertEqual(len(moments), 1)
        self.assertAlmostEqual(moments[0].start, sents[1].start, delta=0.2)

    def test_weak_or_incomplete_clips_are_rejected(self):
        # weak score
        words = make_words([(filler(12, "a"), 12.0), (filler(12, "b"), 12.0)])
        sents = autoclip.split_sentences(words)
        _, rej = autoclip.select_moments([raw_item(sents[0].start, sents[1].end, score=30)], words, 30.0, 1)
        self.assertTrue(any("weak" in r for r in rej), rej)
        # dependent opening, and nothing left to start from
        words = make_words([("And that is exactly why it matters so much to us all.", 12.0), (filler(12, "b"), 12.0)])
        sents = autoclip.split_sentences(words)
        m, rej = autoclip.select_moments([raw_item(sents[0].start, sents[1].end)], words, 30.0, 1)
        self.assertEqual(m, [])
        # greeting + too little after it
        words = make_words([("Hi everyone and welcome back to the channel today.", 10.0), (filler(12, "b"), 10.0)])
        sents = autoclip.split_sentences(words)
        m, rej = autoclip.select_moments([raw_item(sents[0].start, sents[1].end)], words, 30.0, 1)
        self.assertEqual(m, [])
        # introduces the next topic
        words = make_words([(filler(12, "a"), 12.0), ("Next, let us talk about something else entirely.", 12.0)])
        sents = autoclip.split_sentences(words)
        m, rej = autoclip.select_moments([raw_item(sents[0].start, sents[1].end)], words, 30.0, 1)
        self.assertEqual(m, [])

    def test_a_weak_first_sentence_is_dropped_when_enough_remains(self):
        words = make_words([("Hi everyone and welcome back.", 5.0), (filler(14, "b"), 11.0), (filler(14, "c"), 11.0)])
        sents = autoclip.split_sentences(words)
        m, rej = autoclip.select_moments([raw_item(sents[0].start, sents[2].end)], words, 40.0, 1)
        self.assertEqual(len(m), 1, rej)
        self.assertGreaterEqual(m[0].start, sents[1].start - 0.2)
        self.assertIn("weak opening", m[0].note)

    def test_times_stay_inside_the_video_and_clips_do_not_overlap(self):
        words, spans = paragraphs(4)
        total = words[-1].end + 0.3
        raw = [raw_item(spans[0][0], spans[0][1], 80), raw_item(spans[0][0] + 2, spans[0][1] + 5, 70),
               raw_item(spans[3][0], spans[3][1] + 50, 60), raw_item(-5, 10, 90), raw_item(900, 950, 90)]
        moments, rejected = autoclip.select_moments(raw, words, total, 5)
        for m in moments:
            self.assertTrue(0 <= m.start < m.end <= total)
        for a, b in zip(sorted(moments, key=lambda m: m.start), sorted(moments, key=lambda m: m.start)[1:]):
            self.assertLessEqual(a.end, b.start)
        self.assertTrue(any("overlaps" in r for r in rejected))


class FollowUp(unittest.TestCase):
    def run_pick(self, answers, clips=5, words=None, budget_left=None):
        words = words or paragraphs(20)[0]
        calls = []

        def fake_ask(key, model, prompt, budget=None):
            calls.append({"prompt": prompt, "budget": budget, "model": model})
            out = answers[len(calls) - 1]
            if isinstance(out, Exception):
                raise out
            return out, "gemini-3.8-flash"

        buf = io.StringIO()
        with mock.patch.object(autoclip, "ask_gemini", fake_ask), redirect_stdout(buf):
            result = autoclip.pick_moments("k", None, words, autoclip.transcript_lines(words), words[-1].end, clips)
        return result, calls, buf.getvalue()

    def test_follow_up_excludes_the_ranges_already_used_and_fills_the_gap(self):
        words, spans = paragraphs(20)
        first = [raw_item(*spans[0], 90), raw_item(*spans[1], 85)]
        second = [raw_item(*spans[0], 99),                 # repeats a used range: must be dropped
                  raw_item(*spans[5], 80), raw_item(*spans[6], 78), raw_item(*spans[7], 75)]
        (moments, rejected, model), calls, log = self.run_pick([first, second], clips=5, words=words)
        self.assertEqual(len(calls), 2)
        used = f"{spans[0][0]:.0f}-{spans[0][1]:.0f}s"
        self.assertTrue(used in calls[1]["prompt"])
        self.assertTrue("overlaps them" in calls[1]["prompt"])
        self.assertTrue("Return up to 9 candidate" in calls[1]["prompt"], calls[1]["prompt"][:400])  # 3 more clips wanted -> 9
        self.assertLessEqual(calls[1]["budget"], autoclip.TOTAL_BUDGET)
        self.assertEqual(calls[1]["model"], "gemini-3.8-flash")  # stays on the model that worked
        self.assertEqual(len(moments), 5)
        self.assertEqual(sum(1 for m in moments if abs(m.start - spans[0][0]) < 1), 1)
        self.assertTrue(any("already used" in r for r in rejected))

    def test_no_follow_up_when_enough_clips_are_valid(self):
        words, spans = paragraphs(20)
        (moments, _, _), calls, log = self.run_pick([[raw_item(*spans[i], 80 - i) for i in range(5)]], words=words)
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(moments), 5)
        self.assertNotIn("strong clip", log)

    def test_fewer_clips_still_finishes_and_says_so(self):
        words, spans = paragraphs(20)
        (moments, _, _), calls, log = self.run_pick([[raw_item(*spans[0], 80)], []], words=words)
        self.assertEqual(len(moments), 1)
        self.assertIn("Found 1 strong clip(s) out of the requested 5.", log)

    def test_a_failing_follow_up_does_not_fail_the_job(self):
        words, spans = paragraphs(20)
        busy = ClipforgeError("Gemini is busy or unavailable and didn't recover")
        (moments, _, _), calls, log = self.run_pick([[raw_item(*spans[0], 80)], busy], words=words)
        self.assertEqual(len(moments), 1)
        self.assertIn("follow-up request failed", log)
        self.assertIn("Found 1 strong clip(s) out of the requested 5.", log)

    def test_quality_rules_are_not_lowered_to_reach_the_count(self):
        words, spans = paragraphs(20)
        weak = [raw_item(*spans[i], 30) for i in range(1, 6)]  # all below the score floor
        (moments, rejected, _), calls, log = self.run_pick([[raw_item(*spans[0], 80)], weak], words=words)
        self.assertEqual(len(moments), 1)
        self.assertTrue(sum("weak" in r for r in rejected) >= 5)

    def test_log_has_counts_but_never_the_prompt_or_transcript(self):
        words, spans = paragraphs(20, per=3)
        _, calls, log = self.run_pick([[raw_item(*spans[0], 80)], []], words=words)
        self.assertNotIn("p3s1_", log)        # transcript words
        self.assertNotIn("TRANSCRIPT:", log)  # prompt text


class SavedTranscript(unittest.TestCase):
    """Uses a transcript saved by an earlier run (if there is one); every Gemini answer is made up."""

    def load(self):
        for f in sorted((ROOT / "outputs" / ".clipforge_web" / "cache").glob("transcript-*.json")):
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
                words = [Word(a, b, t) for a, b, t in data["words"]]
                if len(words) > 800 and data["length"] > 240:
                    return words, float(data["length"])
            except (OSError, ValueError, KeyError):
                continue
        return None

    def test_fifteen_misaligned_candidates_become_five_clean_clips(self):
        loaded = self.load()
        if not loaded:
            self.skipTest("no saved transcript on this machine")
        words, total = loaded
        sents = autoclip.split_sentences(words)
        # 15 candidates laid out across the video, each deliberately a bit off: starting mid-sentence and
        # ending a word or two into the next sentence, like a real model's imprecise timestamps.
        raw, cursor, n = [], 0, 0
        while n < 15 and cursor < len(sents):
            i = cursor
            while i < len(sents) - 1 and sents[i].end - sents[cursor].start < 24:
                i += 1
            if i < len(sents) - 1 and sents[i].end - sents[cursor].start <= 55:
                start = sents[cursor].start + 1.2
                end = words[sents[i + 1].first].end
                raw.append(raw_item(start, end, 90 - 3 * n, f"Pick {n}"))
                n += 1
            cursor = i + 1
        self.assertGreaterEqual(len(raw), 8)
        moments, rejected = autoclip.select_moments(raw, words, total, 5)
        self.assertEqual(len(moments), min(5, len(moments)))
        self.assertGreaterEqual(len(moments), 3)
        starts = [s.start for s in sents]
        ends = [s.end for s in sents]
        for m in moments:
            self.assertTrue(autoclip.MIN_CLIP <= m.duration <= autoclip.MAX_CLIP, m.duration)
            self.assertTrue(0 <= m.start < m.end <= total)
            self.assertTrue(any(-0.01 <= s - m.start <= 0.16 for s in starts), "start isn't a sentence start")
            self.assertTrue(any(0 <= m.end - e <= 0.4 for e in ends), "end isn't a sentence end")
        ordered = sorted(moments, key=lambda m: m.start)
        for a, b in zip(ordered, ordered[1:]):
            self.assertLessEqual(a.end, b.start)


if __name__ == "__main__":
    unittest.main()
