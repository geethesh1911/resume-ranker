"""Drives the dashboard itself, without a browser."""

import shutil
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("sentence_transformers")
from streamlit.testing.v1 import AppTest

from resume_ranker.llm import client

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "resumes"
pytestmark = pytest.mark.skipif(not SAMPLE.is_dir(), reason="sample resumes not present")


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    d = tmp_path_factory.mktemp("cv")
    for pool in ("ACCOUNTANT", "ENGINEERING"):
        (d / pool).mkdir()
        for p in sorted((SAMPLE / pool).glob("*.pdf"))[:12]:
            shutil.copy(p, d / pool)
    (d / "broken.pdf").write_bytes(b"not a pdf")
    for name in ("resume.docx", "sidebar.doc"):
        shutil.copy(ROOT / "tests" / "data" / name, d / "ACCOUNTANT")
    return d


def start(folder):
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=110).run()
    at.sidebar.text_input[0].set_value(str(folder))
    return at


def button(at, label):
    return next(b for b in at.button if b.label == label)


def test_full_run(folder, monkeypatch):
    monkeypatch.setattr(client, "available", lambda: [client.Model("Test", "stand-in", "http://test")])
    monkeypatch.setattr(client, "ask", lambda model, system, user, schema: {"line": 1, "verdict": "met"})
    at = start(folder)
    next(s for s in at.selectbox if s.label == "Or try an example").select("Accountant").run()
    button(at, "Rank resumes").click().run()
    assert not at.exception, at.exception
    table = next(d.value for d in at.dataframe if "Match" in d.value)
    assert len(table) == 15 and list(table["Match"]) == sorted(table["Match"], reverse=True)
    assert all(str(c).endswith((".pdf", ".docx", ".doc")) for c in table["Candidate"])

    def resize(n):
        next(i for i in at.number_input if i.label == "How many candidates to show").set_value(n).run()

    for n in (3, 20):  # no new ranking needed
        resize(n)
        assert len(next(d.value for d in at.dataframe if "Match" in d.value)) == n and not at.warning
    resize(100)  # deeper search than was run
    assert any("settings have changed" in w.value for w in at.warning)
    resize(15)
    button(at, "Check borderline candidates").click().run()
    assert not at.exception, at.exception
    table = next(d.value for d in at.dataframe if "Match" in d.value)
    assert len(table) == 15 and {"Top score", "After check"} == set(table["Chosen by"])
    words = [r for r in at.session_state["run"]["out"]["results"] if r["doc"]["file"] in ("resume.docx", "sidebar.doc")]
    assert len(words) == 2  # Word files are ranked too
    at.session_state["view"] = "Left out"
    at.run()
    assert any("Not a PDF" in str(d.value.values) for d in at.dataframe if "Reason" in d.value)
    assert any("Spot check" in m.value for m in at.markdown) and any("Score before" in d.value for d in at.dataframe)
    at.session_state["view"] = "Evidence"
    at.run()
    assert not at.exception and any("Quote from the resume" in d.value for d in at.dataframe)
    at.session_state["view"] = "Fairness check"
    at.run()
    button(at, "Run the check").click().run()
    assert at.session_state["view"] == "Fairness check"
    assert not at.exception and any("Largest score change" in s.value for s in [*at.success, *at.error])
    at.sidebar.slider[0].set_value(10).run()
    assert any("settings have changed" in w.value for w in at.warning)


def test_missing_folder_and_empty_folder(tmp_path):
    at = start(tmp_path / "nope").run()
    assert at.sidebar.error and not at.exception
    at = start(tmp_path)
    next(s for s in at.selectbox if s.label == "Or try an example").select("Manufacturing Engineer").run()
    button(at, "Rank resumes").click().run()
    assert any("no PDF or Word files" in e.value for e in at.error) and not at.exception
