
import json, os

def test_seed_schema():
    path = os.path.join("data", "demo", "seed_nli.jsonl")
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            assert set(r.keys()) == {"id", "premise", "hypothesis", "label"}
            assert r["label"] in {"entailment", "neutral", "contradiction"}
