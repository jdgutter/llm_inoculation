
from typing import Dict, List
import random

ANTONYM_MAP = {
    "hot": "cold", "cold": "hot",
    "always": "never", "never": "always",
    "more": "less", "less": "more",
    "fast": "slow", "slow": "fast",
    "under": "over", "over": "under",
}

def negation_flip(h: str) -> str:
    tokens = h.split()
    if "not" in tokens:
        tokens.remove("not")
    else:
        idx = 0 if len(tokens) < 2 else 1
        tokens.insert(idx, "not")
    return " ".join(tokens)

def antonym_sub(h: str) -> str:
    tokens = h.split()
    for i, t in enumerate(tokens):
        if t.lower() in ANTONYM_MAP and random.random() < 0.7:
            tokens[i] = ANTONYM_MAP[t.lower()]
            break
    return " ".join(tokens)

def distractor_clause(h: str) -> str:
    distractors = [
        "despite earlier reports",
        "according to some witnesses",
        "in rare circumstances",
        "unless otherwise stated"
    ]
    return h + ", " + random.choice(distractors)

def hedge_insert(h: str) -> str:
    hedges = ["probably", "likely", "apparently", "possibly"]
    tokens = h.split()
    if tokens:
        tokens.insert(min(1, len(tokens)-1), random.choice(hedges))
    return " ".join(tokens)

STRATEGY_FUNCS = {
    "negation_flip": negation_flip,
    "antonym_sub": antonym_sub,
    "distractor_clause": distractor_clause,
    "hedge_insert": hedge_insert,
}

def make_adversarial(row: Dict, strategies: List[str], k: int = 2) -> List[Dict]:
    outs = []
    for _ in range(k):
        h = row["hypothesis"]
        for s in strategies:
            h = STRATEGY_FUNCS[s](h)
        outs.append({"premise": row["premise"], "hypothesis": h, "label": row["label"]})
    return outs
