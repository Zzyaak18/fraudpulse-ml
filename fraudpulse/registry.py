"""Small local release registry. Only an operator may switch the serving alias."""

import argparse
import os
import shutil
from pathlib import Path

from .common import digest, read, save
from .online import Predictor


def resolve(root):
    root = Path(root)
    if (root / "aliases.json").is_file():
        return root / read(root / "aliases.json")["champion"]
    return root


def promote(source, root):
    source, root = Path(source), Path(root)
    m = Predictor(source)
    version = "fp-" + m.meta["sha256"][:10]
    if m.meta["model_version"] != version or not 0 < m.meta["threshold"] < 1:
        raise ValueError("bad release metadata")
    target = root / version
    root.mkdir(exist_ok=True, parents=True)
    alias = root / "aliases.json"
    old = read(alias)["champion"] if alias.exists() else None
    if old:
        prev = Predictor(root / old)
        if m.meta["validation_ap"] <= prev.meta["validation_ap"]:
            raise ValueError("candidate must improve validation AP")
    if not target.exists():
        target.mkdir()
        for file in ["model.json", "model.cbm"]:
            shutil.copyfile(source / file, target / file)
    if digest(source / "model.json") != digest(target / "model.json"):
        raise ValueError("immutable release")
    Predictor(target)
    switch(root, version, old)


def switch(root, new, old):
    temp = root / "aliases.tmp"
    save(temp, dict(champion=new, previous=old))
    os.replace(temp, root / "aliases.json")


def rollback(root):
    root = Path(root)
    aliases = read(root / "aliases.json")
    old = aliases.get("previous")
    if not old:
        raise ValueError("no previous release")
    Predictor(root / old)
    switch(root, old, aliases["champion"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["promote", "rollback"])
    p.add_argument("--root", default="data/registry")
    p.add_argument("--source", default="artifacts")
    args = p.parse_args()
    if args.action == "promote":
        promote(args.source, args.root)
    else:
        rollback(args.root)
    print(resolve(args.root))
