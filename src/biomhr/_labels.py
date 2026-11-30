"""Stable readable labels paired with their native catalog or model IDs."""

from collections import Counter
import re

from ._muscle_names import anatomical_names


_WORDS = {
    "abd": "abduction", "add": "adduction", "ank": "ankle", "dev": "deviation",
    "elv": "elevation", "ext": "extension", "flex": "flexion", "rot": "rotation",
    "sup": "supination", "pron": "pronation", "tx": "X translation",
    "ty": "Y translation", "tz": "Z translation", "AR": "axial rotation",
    "FE": "flexion/extension", "LB": "lateral bending",
}
_DIGITS = {"TH": "Thumb", "IF": "Index finger", "MF": "Middle finger",
           "RF": "Ring finger", "LF": "Little finger"}
_DIGIT_MOTION = {
    "adb": "abduction", "abd": "abduction", "add": "adduction",
    "mcp": "metacarpophalangeal flexion", "pip": "proximal interphalangeal flexion",
    "dip": "distal interphalangeal flexion", "ip": "interphalangeal flexion",
    "cmc": "carpometacarpal motion",
}
_SIDES = {"l": "Left ", "r": "Right ", "left": "Left ", "right": "Right "}


def readable_id(identifier):
    main, separator, component = str(identifier).partition(".")
    words = main.split("_")
    side = ""
    if len(words) > 1:
        if words[0] in _SIDES:
            side = _SIDES[words.pop(0)]
        elif words[-1] in _SIDES:
            side = _SIDES[words.pop()]
    text = " ".join(_WORDS.get(word, word) for word in words)
    if match := re.fullmatch(r"(TH|IF|MF|RF|LF)([a-z]+)", text):
        digit, motion = match.groups()
        text = _DIGITS[digit] + " " + _DIGIT_MOTION.get(motion, motion)
    if "_".join(words) == "pro_sup":
        text = "forearm pronation/supination"
    label = (side + text).strip()
    if separator:
        label += f" · {component.upper() if component in 'xyz' and len(component) == 1 else component}"
    return label[:1].upper() + label[1:]


def label_map(identifiers, *, muscle=False):
    ids = list(map(str, identifiers))
    mapping = anatomical_names(ids) if muscle else {name: readable_id(name) for name in ids}
    duplicate = Counter(mapping.values())
    return {
        key: label if duplicate[label] == 1 else f"{label} ({key})"
        for key, label in mapping.items()
    }


def labeled(table, labels, *, muscle=False, axis="columns"):
    if labels == "model":
        return table
    if labels != "full":
        raise ValueError("Use labels='full' or labels='model'.")
    mapping = label_map(getattr(table, axis), muscle=muscle)
    table = table.rename(**{axis: mapping})
    table.attrs["model_to_label"] = mapping
    if isinstance(units := table.attrs.get("units"), dict):
        table.attrs["units"] = {mapping.get(key, key): value for key, value in units.items()}
    return table
