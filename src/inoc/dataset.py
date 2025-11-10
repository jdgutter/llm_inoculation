
from typing import List, Dict
import json

def read_jsonl(path: str) -> List[Dict]:
    out = []
    with open(path) as f:
        for line in f:
            out.append(json.loads(line))
    return out

def to_features(rows: List[Dict]) -> Dict[str, list]:
    # Very small toy featurizer: bag-of-words length and lexical overlap counts
    def bow_len(s: str) -> int:
        return len(s.lower().split())

    def overlap(a: str, b: str) -> int:
        A = set(a.lower().split())
        B = set(b.lower().split())
        return len(A & B)

    X, y = [], []
    for r in rows:
        p, h = r["premise"], r["hypothesis"]
        X.append([bow_len(p), bow_len(h), overlap(p, h)])
        y.append({"entailment": 0, "neutral": 1, "contradiction": 2}[r["label"]])
    return {"X": X, "y": y}
