"""Anatomical display names for MyoFullBody actuator IDs."""

from functools import lru_cache
import json
from pathlib import Path


@lru_cache(maxsize=1)
def _catalog():
    path = Path(__file__).with_name("assets") / "myofullbody_muscle_names.json"
    return json.loads(path.read_text(encoding="utf-8"))


def anatomical_names(model_ids):
    """Return names in model order and retain IDs for custom actuators."""
    catalog = _catalog()
    return {name: catalog.get(name, name) for name in map(str, model_ids)}
