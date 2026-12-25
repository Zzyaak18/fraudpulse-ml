"""Pack the measured replay into one offline, dependency-free document."""

import json
from pathlib import Path

from .common import read


def render() -> str:
    data = {
        name: read(f"reports/{name}.json")
        for name in [
            "days",
            "cases",
            "experiments",
            "test",
            "drift",
            "queue_audit",
        ]
    }
    data["meta"] = read("artifacts/model.json")
    if (
        data["meta"]["model_version"] != data["test"]["model"]
        or data["test"]["model"] != data["queue_audit"]["version"]
    ):
        raise ValueError("reports and serving model differ; run make evaluate first")
    if Path("reports/load.json").exists():
        bench = read("reports/load.json")
        if bench["model"] == data["meta"]["model_version"]:
            data["load"] = bench
    html = Path("web/template.html").read_text(encoding="utf-8")
    html = html.replace("/*STYLE*/", Path("web/style.css").read_text(encoding="utf-8"))
    html = html.replace("/*APP*/", Path("web/replay.js").read_text(encoding="utf-8"))
    blob = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace(
        "</", "<\\/"
    )
    return html.replace("__REPLAY__", blob)


def build():
    Path("web/index.html").write_text(render(), encoding="utf-8")


if __name__ == "__main__":
    build()
