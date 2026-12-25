import hashlib
import json
from pathlib import Path

import numpy as np

DAY = 86400
ORIGIN = 1522540800
SPLITS = {
    "warmup": (1, 14),
    "train": (15, 106),
    "validation": (114, 134),
    "calibration": (142, 155),
    "test": (163, 183),
}
FOLDS = [(48, 56, 65), (68, 76, 85), (89, 97, 106)]
BASE = ["amount", "hour", "weekday"]
CLIENT = [
    "n1h",
    "n24",
    "sum24",
    "n14d",
    "mean14",
    "sd14",
    "since",
    "ratio",
    "z_amount",
    "velocity",
]
TERMINAL = ["visits24", "sales24", "visits14", "known", "bad", "bad_rate"]
PAIR = ["pair14", "new_pair", "pair_since", "reach24", "diversity24"]
ALL = BASE + CLIENT + TERMINAL + PAIR
VERSION = "seconds-v1"


def subset(df, part):
    return df[df.day.between(*SPLITS[part])]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, data):
    Path(path).write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
            default=lambda x: x.item() if isinstance(x, np.generic) else str(x),
        )
        + "\n",
        encoding="utf-8",
    )


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
