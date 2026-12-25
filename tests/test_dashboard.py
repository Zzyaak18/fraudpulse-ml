from pathlib import Path

from fraudpulse.dashboard import render


def test_standalone_report_matches_committed_inputs():
    # The standalone file is both the GitHub download and the page served by FastAPI.
    html = render()
    assert "/*APP*/" not in html and "/*STYLE*/" not in html
    assert "__REPLAY__" not in html
    assert html == Path("web/index.html").read_text(encoding="utf-8"), (
        "run make dashboard"
    )
