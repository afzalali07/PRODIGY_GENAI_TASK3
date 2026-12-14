"""CLI & report runner for from-scratch N-gram and Markovify text generation."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List

import markovify

from markov_chain import NGramMarkovChain

TASK_DIR = Path(__file__).resolve().parent.parent
OBS_CORPUS = TASK_DIR / "data" / "observatory_prose.txt"
CYBER_CORPUS = TASK_DIR / "data" / "cyberpunk_proverbs.txt"


def load_lines(path: Path) -> List[str]:
    """Load non-empty lines from a corpus text file."""
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_markovify_samples(seed: int = 42) -> Dict[str, object]:
    """Build single-corpus and weighted-blended Markovify models and sample sentences."""
    random.seed(seed)
    obs_text = OBS_CORPUS.read_text(encoding="utf-8")
    cyber_text = CYBER_CORPUS.read_text(encoding="utf-8")

    obs_model = markovify.Text(obs_text, state_size=2)
    cyber_model = markovify.Text(cyber_text, state_size=2)
    blended_model = markovify.combine([obs_model, cyber_model], [1.2, 1.0])

    def sample_unique(model: markovify.Text, count: int, max_chars: int | None = None) -> List[str]:
        results: List[str] = []
        for _ in range(count * 10):
            if len(results) >= count:
                break
            sent = (
                model.make_short_sentence(max_chars, tries=100)
                if max_chars
                else model.make_sentence(tries=100)
            )
            if sent and sent not in results:
                results.append(sent)
        return results

    return {
        "observatory_state2": sample_unique(obs_model, 4),
        "cyberpunk_state2": sample_unique(cyber_model, 4),
        "blended_observatory_cyberpunk": sample_unique(blended_model, 5),
        "short_sentences_85chars": sample_unique(blended_model, 3, max_chars=85),
    }


def generate_report(output_dir: Path, seed: int = 42) -> None:
    """Run all Markov experiments and export markdown samples + JSON statistics."""
    output_dir.mkdir(parents=True, exist_ok=True)
    combined_lines = load_lines(OBS_CORPUS) + load_lines(CYBER_CORPUS)

    char_configs = [3, 5, 7]
    word_configs = [1, 2, 3]

    stats_summary: Dict[str, object] = {
        "corpus_lines": len(combined_lines),
        "char_models": [],
        "word_models": [],
    }
    md_lines: List[str] = [
        "# Markov Chain Text Generation Report",
        "",
        f"Trained on `{len(combined_lines)}` sentences across `observatory_prose.txt` and `cyberpunk_proverbs.txt`.",
        "",
        "## 1. Character-Level N-Gram Markov Chains (From Scratch)",
        "",
    ]

    for order in char_configs:
        model = NGramMarkovChain(order=order, mode="char").fit(combined_lines)
        stats_summary["char_models"].append(model.stats())
        md_lines.append(f"### Character Order `n={order}` (states={model.stats()['unique_states']})")
        for idx in range(3):
            sample = model.generate(max_tokens=110, temperature=0.9, seed=seed + order * 10 + idx)
            md_lines.append(f"- {sample}")
        md_lines.append("")

    md_lines.extend(["## 2. Word-Level N-Gram Markov Chains (From Scratch)", ""])
    for order in word_configs:
        model = NGramMarkovChain(order=order, mode="word").fit(combined_lines)
        stats_summary["word_models"].append(model.stats())
        md_lines.append(f"### Word Order `n={order}` (states={model.stats()['unique_states']})")
        for idx in range(3):
            sample = model.generate(max_tokens=28, temperature=1.0, seed=seed + order * 20 + idx)
            md_lines.append(f"- {sample}")
        md_lines.append("")

    md_lines.extend(
        [
            "### Prefix-Seeded Word Generation (`n=2`, seed_text=`\"Neon rain\"` / `\"The copper\"`)",
            "",
        ]
    )
    word2 = NGramMarkovChain(order=2, mode="word").fit(combined_lines)
    for idx, prefix in enumerate(("Neon rain", "The copper", "Every smart")):
        sample = word2.generate(max_tokens=24, seed_text=prefix, seed=seed + idx)
        md_lines.append(f"- `{prefix}` → {sample}")
    md_lines.append("")

    markovify_results = build_markovify_samples(seed=seed)
    stats_summary["markovify_samples"] = markovify_results

    md_lines.extend(["## 3. Markovify (`state_size=2`) & Weighted Model Blending", ""])
    section_titles = {
        "observatory_state2": "Observatory Prose (`markovify.Text`, `state_size=2`)",
        "cyberpunk_state2": "Cyberpunk Proverbs (`markovify.Text`, `state_size=2`)",
        "blended_observatory_cyberpunk": "Blended Model (`markovify.combine([1.2, 1.0])`)",
        "short_sentences_85chars": "Short Constrained Sentences (`<= 85` chars)",
    }
    for key, title in section_titles.items():
        md_lines.append(f"### {title}")
        for sent in markovify_results[key]:
            md_lines.append(f"- {sent}")
        md_lines.append("")

    report_path = output_dir / "markov_samples.md"
    stats_path = output_dir / "markov_stats.json"
    report_path.write_text("\n".join(md_lines), encoding="utf-8")
    stats_path.write_text(json.dumps(stats_summary, indent=2), encoding="utf-8")
    print(f"Saved Markov report to: {report_path}")
    print(f"Saved Markov stats to:  {stats_path}")


def run_cli(args: argparse.Namespace) -> None:
    """Run report generation or single-mode CLI sampling."""
    if args.report:
        generate_report(args.out_dir, seed=args.seed)
        return

    lines = load_lines(args.corpus)
    model = NGramMarkovChain(order=args.order, mode=args.mode).fit(lines)
    print(f"Model stats: {model.stats()}\n")
    for idx in range(args.num_samples):
        out = model.generate(
            max_tokens=args.max_tokens,
            seed_text=args.seed_text,
            temperature=args.temperature,
            seed=args.seed + idx,
        )
        print(f"[{idx + 1}] {out}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Markov Chain text generation.")
    parser.add_argument("--report", action="store_true", help="Generate full comparison report.")
    parser.add_argument("--corpus", type=Path, default=OBS_CORPUS)
    parser.add_argument("--mode", type=str, default="word", choices=["word", "char"])
    parser.add_argument("--order", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=28)
    parser.add_argument("--seed-text", type=str, default=None)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--num-samples", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=TASK_DIR / "outputs")
    return parser.parse_args()


if __name__ == "__main__":
    run_cli(parse_args())
