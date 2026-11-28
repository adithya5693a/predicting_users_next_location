"""Models package (Member 3). Use `get_model(name)` to build a predictor."""
from __future__ import annotations

from .base import Predictor
from .baseline import BaselineModel
from .markov import MarkovModel

_MODELS = {"baseline": BaselineModel, "markov": MarkovModel}

__all__ = ["Predictor", "get_model"]


def get_model(name: str) -> Predictor:
    """Return an UNFITTED predictor for "baseline" or "markov".

    Call `.fit(train_df)` on the result before predicting. Unknown names
    raise ValueError.

    Example:
        >>> m = get_model("markov"); m.fit(train_df); m.predict_topk(["a"], 5)
    """
    if not isinstance(name, str) or name not in _MODELS:
        raise ValueError(f"Unknown model {name!r}. Choose one of: {sorted(_MODELS)}")
    return _MODELS[name]()
