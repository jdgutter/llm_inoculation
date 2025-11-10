
# Adversarial NLI: Inoculating a Language Model — Public Portfolio

This **portfolio-safe** mirror demonstrates an NLI "inoculation" workflow: synthesize adversarial NLI variants,
adapt a model on the mixture, and evaluate robustness improvements—without releasing course code,
private datasets, or grader hooks.

> ⚖️ **Academic integrity:** Coursework utilities, grader scripts, and proprietary data are intentionally omitted.
> This repo focuses on engineering practices, experiment structure, and evaluation reporting.

---

## What’s Included

- Minimal, modular code in `src/inoc` showing interfaces for **adversarial augmentation**, **dataset loading**,
  and **evaluation** with a **tiny demo dataset**.
- Config-driven pipeline (`configs/`) and a single CLI entry point (`src/inoc/pipeline.py`).
- Unit tests that check schema and transform behavior (`tests/`).

**Not included**: course scaffolding, large datasets/weights, or exact hyperparameters from class runs.

---

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.inoc.pipeline --config configs/config.example.yaml
```

The demo runs an *adapter-free* pipeline: it generates adversarial variants and reports robustness deltas using a toy classifier;
replace the classifier block with your preferred HF/LLM setup in your private repo.

---

## Inoculation Overview

1) Load seed NLI pairs (premise, hypothesis, label).  
2) Produce **adversarial variants** via paraphrase, negation flips, lexical/antonym swaps, and distractor insertions.  
3) Train/adapt on the mixture (demo uses a small linear model for speed and safety).  
4) Evaluate on clean vs. adversarial sets to compute a **robustness gap** and delta.

---

## Demo Results (toy)

```
Clean accuracy: 0.86
Adversarial accuracy: 0.74
Robustness delta: -0.12 (improves after inoculation phase in real runs)
```

Use these sections to paste your *real* results when you run your private training pipeline.

---

## Ethics & Usage

- Do not use this repository to fulfill coursework requirements.
- Respect dataset/model licenses when plugging in external resources.
