"""From-scratch character-level and word-level N-gram Markov chain text generator."""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Sequence, Tuple

BEGIN = "__BEGIN__"
END = "__END__"


class NGramMarkovChain:
    """Statistical N-gram Markov model supporting character and word transitions."""

    def __init__(self, order: int = 2, mode: str = "word") -> None:
        if order < 1:
            raise ValueError("Markov chain order must be >= 1.")
        if mode not in {"word", "char"}:
            raise ValueError("mode must be 'word' or 'char'.")
        self.order = order
        self.mode = mode
        self.transitions: Dict[Tuple[str, ...], Counter[str]] = defaultdict(Counter)
        self.starts: List[Tuple[str, ...]] = []
        self.num_sequences = 0

    def _tokenize(self, line: str) -> List[str]:
        if self.mode == "word":
            return line.strip().split()
        return list(line.strip())

    def _detokenize(self, tokens: Sequence[str]) -> str:
        if self.mode == "word":
            return " ".join(tokens)
        return "".join(tokens)

    def fit(self, lines: Iterable[str]) -> "NGramMarkovChain":
        """Learn empirical transition frequencies from a collection of text lines."""
        for raw_line in lines:
            tokens = self._tokenize(raw_line)
            if not tokens:
                continue

            self.num_sequences += 1
            if self.mode == "word":
                padded = [BEGIN] * self.order + tokens + [END]
                self.starts.append(tuple(padded[: self.order]))
                for idx in range(len(padded) - self.order):
                    state = tuple(padded[idx : idx + self.order])
                    nxt = padded[idx + self.order]
                    self.transitions[state][nxt] += 1
            else:
                if len(tokens) <= self.order:
                    continue
                self.starts.append(tuple(tokens[: self.order]))
                padded = tokens + [END]
                for idx in range(len(padded) - self.order):
                    state = tuple(padded[idx : idx + self.order])
                    nxt = padded[idx + self.order]
                    self.transitions[state][nxt] += 1

        if not self.transitions:
            raise ValueError("No valid training sequences found for Markov model.")
        return self

    def probabilities(self, state: Tuple[str, ...]) -> Dict[str, float]:
        """Return normalized transition probability distribution P(next | state)."""
        counts = self.transitions.get(state)
        if not counts:
            return {}
        total = sum(counts.values())
        return {token: count / total for token, count in counts.items()}

    def _sample_next(
        self,
        state: Tuple[str, ...],
        rng: random.Random,
        temperature: float = 1.0,
    ) -> str:
        counts = self.transitions.get(state)
        if not counts:
            return END
        tokens = list(counts.keys())
        raw_weights = list(counts.values())
        if temperature <= 0:
            best_idx = max(range(len(raw_weights)), key=lambda i: raw_weights[i])
            return tokens[best_idx]
        if not math.isclose(temperature, 1.0):
            weights = [w ** (1.0 / temperature) for w in raw_weights]
        else:
            weights = [float(w) for w in raw_weights]
        return rng.choices(tokens, weights=weights, k=1)[0]

    def generate(
        self,
        max_tokens: int = 40,
        seed_text: str | None = None,
        temperature: float = 1.0,
        seed: int | None = None,
    ) -> str:
        """Sample a coherent sequence from the learned transition table."""
        rng = random.Random(seed)

        if seed_text:
            seed_tokens = self._tokenize(seed_text)
            if self.mode == "word":
                if len(seed_tokens) < self.order:
                    pad = [BEGIN] * (self.order - len(seed_tokens))
                    state = tuple(pad + seed_tokens)
                else:
                    state = tuple(seed_tokens[-self.order :])
                generated = list(seed_tokens)
            else:
                if len(seed_tokens) < self.order:
                    state = rng.choice(self.starts)
                    generated = list(state)
                else:
                    state = tuple(seed_tokens[-self.order :])
                    generated = list(seed_tokens)
        else:
            state = rng.choice(self.starts)
            generated = [] if self.mode == "word" else list(state)

        for _ in range(max_tokens):
            nxt = self._sample_next(state, rng=rng, temperature=temperature)
            if nxt == END:
                break
            generated.append(nxt)
            state = tuple((*state[1:], nxt))

        return self._detokenize(generated)

    def stats(self) -> Dict[str, int | str]:
        """Return summary statistics of the fitted Markov transition table."""
        total_transitions = sum(sum(c.values()) for c in self.transitions.values())
        unique_next = len({tok for c in self.transitions.values() for tok in c})
        return {
            "mode": self.mode,
            "order": self.order,
            "sequences": self.num_sequences,
            "unique_states": len(self.transitions),
            "unique_targets": unique_next,
            "total_transitions": total_transitions,
        }
