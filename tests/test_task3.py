"""Unit tests for Task 3 from-scratch N-gram Markov chains and Markovify output."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

TASK_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = TASK_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from generate_markov import build_markovify_samples, load_lines  # noqa: E402
from markov_chain import BEGIN, NGramMarkovChain  # noqa: E402


class TestNGramMarkovChain(unittest.TestCase):
    """Test word-level and char-level Markov transitions, sampling, and validation."""

    SAMPLE_LINES = [
        "bright stars shine above cold peaks",
        "bright stars guide ships across dark water",
        "cold water meets quiet basalt stones",
    ]

    def test_word_probabilities_sum_to_one(self) -> None:
        mc = NGramMarkovChain(order=1, mode="word").fit(self.SAMPLE_LINES)
        probs = mc.probabilities(("bright",))
        self.assertEqual(probs, {"stars": 1.0})

        probs_stars = mc.probabilities(("stars",))
        self.assertTrue(math.isclose(sum(probs_stars.values()), 1.0))
        self.assertEqual(set(probs_stars.keys()), {"shine", "guide"})

        begin_probs = mc.probabilities((BEGIN,))
        self.assertTrue(math.isclose(sum(begin_probs.values()), 1.0))

    def test_seeded_generation_is_deterministic(self) -> None:
        mc = NGramMarkovChain(order=2, mode="word").fit(self.SAMPLE_LINES)
        out_a = mc.generate(max_tokens=15, seed_text="bright stars", seed=123)
        out_b = mc.generate(max_tokens=15, seed_text="bright stars", seed=123)
        self.assertEqual(out_a, out_b)
        self.assertTrue(out_a.startswith("bright stars"))

    def test_char_mode_generates_non_empty_text(self) -> None:
        mc = NGramMarkovChain(order=3, mode="char").fit(self.SAMPLE_LINES)
        out = mc.generate(max_tokens=40, seed=7)
        self.assertGreater(len(out), 3)

    def test_invalid_arguments_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            NGramMarkovChain(order=0, mode="word")
        with self.assertRaises(ValueError):
            NGramMarkovChain(order=2, mode="token")

    def test_corpora_and_markovify_blending(self) -> None:
        obs = load_lines(TASK_DIR / "data" / "observatory_prose.txt")
        cyber = load_lines(TASK_DIR / "data" / "cyberpunk_proverbs.txt")
        self.assertEqual(len(obs), 40)
        self.assertEqual(len(cyber), 30)

        samples = build_markovify_samples(seed=42)
        self.assertGreaterEqual(len(samples["blended_observatory_cyberpunk"]), 1)
        for short_sent in samples["short_sentences_85chars"]:
            self.assertLessEqual(len(short_sent), 85)


if __name__ == "__main__":
    unittest.main()
