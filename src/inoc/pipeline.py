
import json, yaml, typer, os
from pathlib import Path

from .dataset import read_jsonl, to_features
from .augment import make_adversarial
from .train import train_toy
from .eval import eval_toy

app = typer.Typer(add_completion=False)

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

@app.command()
def main(config: str = typer.Option(..., help="Path to YAML config")):
    with open(config, "r") as f:
        cfg = yaml.safe_load(f)

    out_dir = Path(cfg.get("out_dir", "artifacts/demo"))
    ensure_dir(out_dir)

    seed_rows = read_jsonl(cfg["data"]["seed_path"])

    adv_count = cfg["data"].get("adv_count_per_example", 2)
    strategies = cfg["augmentation"]["strategies"]
    adv_rows = []
    for r in seed_rows:
        adv_rows.extend(make_adversarial(r, strategies, k=adv_count))

    features_seed = to_features(seed_rows)
    train_out = train_toy(features_seed["X"], features_seed["y"],
                          test_size=cfg["train"].get("test_size", 0.2),
                          random_state=cfg["train"].get("random_state", 13))
    model = train_out["clf"]

    clean_acc = train_out["clean_acc"]
    features_adv = to_features(adv_rows)
    adv_acc = eval_toy(model, features_adv["X"], features_adv["y"])

    report = {
        "clean_accuracy": clean_acc,
        "adversarial_accuracy": adv_acc,
        "robustness_delta": adv_acc - clean_acc,
        "n_seed": len(seed_rows),
        "n_adversarial": len(adv_rows),
        "strategies": strategies
    }
    with open(out_dir / "report.json", "w") as f:
        json.dump(report, f, indent=2)

    typer.echo(json.dumps(report, indent=2))
    typer.echo("Done.")

if __name__ == "__main__":
    app()
