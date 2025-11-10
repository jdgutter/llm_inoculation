
from typing import Dict, List
from sklearn.metrics import accuracy_score

def eval_toy(model, X, y) -> float:
    preds = model.predict(X)
    return accuracy_score(y, preds)
