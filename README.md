# Task 3: Text Generation with Markov Chains

Statistical text generation using **Markov chains**, implementing both **from-scratch character/word N-gram transition models** (inspired by Allison Parrish's *Predictive Text and Text Generation*) and **`markovify` sentence synthesis & weighted corpus blending**.

## Folder Structure

```text

├── data/
│   ├── observatory_prose.txt          # 40 poetic observatory sentences
│   └── cyberpunk_proverbs.txt         # 30 neon-city technical sentences
├── src/
│   ├── __init__.py
│   ├── markov_chain.py                # NGramMarkovChain (char & word modes, P(next|state), temperature)
│   └── generate_markov.py             # CLI & report runner (from-scratch + markovify blending)
├── tests/
│   └── test_task3.py                  # 5 unit tests for probabilities, seeding, char/word modes, blending
├── outputs/
│   ├── markov_samples.md              # Generated samples across char/word orders & blended models
│   └── markov_stats.json              # State counts, transition counts, and sampled outputs
├── Task_3_Markov_Text_Generation.ipynb
├── requirements.txt
└── README.md
```

## Highlights & Observed Metrics

Trained across `70` sentences (`40` Observatory Prose + `30` Cyberpunk Proverbs):

- **From-Scratch Character-Level N-Grams (`src/markov_chain.py`)**:
  - `n=3`: `1,914` unique states — captures short phonetic patterns and invents plausible words (`"Seismoots alls betric..."`).
  - `n=5`: `4,698` unique states — forms valid words and fresh recombinations (`"Glass elevators in subterranean vaults below."`).
  - `n=7`: `5,550` unique states — closely mirrors full phrasal clauses.
- **From-Scratch Word-Level N-Grams (`src/markov_chain.py`)**:
  - `n=1` (`692` states), `n=2` (`950` states), `n=3` (`967` states) over `1,052` total transitions, supporting `seed_text` prefix continuation and `temperature` scaling.
- **Markovify (`state_size=2`) & Weighted Blending (`markovify.combine([1.2, 1.0])`)**:
  - Blends vocabulary from both corpora into hybrid sentences (e.g., *"Signal towers blink amber codes across the quiet valley floor."*), plus length-constrained generation via `make_short_sentence(85)`.

## How to Run

1. **Install dependency:**
   ```bash
   pip install -r "requirements.txt"
   ```

2. **Generate full comparison report & stats:**
   ```bash
   python "src/generate_markov.py" --report --seed 42
   ```

3. **Run interactive/CLI sampling:**
   ```bash
   python "src/generate_markov.py" --mode word --order 2 --seed-text "Neon rain" --corpus "data/cyberpunk_proverbs.txt"
   ```

4. **Run unit tests:**
   ```bash
   python -m unittest discover -s "tests" -v
   ```
