"""Ranking behaviour with the real models."""

import copy

import pytest

pytest.importorskip("sentence_transformers")
import pymupdf

from resume_ranker.ingestion.extract import clean_text
from resume_ranker.ingestion.parse import parse_resume
from resume_ranker.ingestion.store import process_bytes
from resume_ranker.ranking import fairness, search

JOBS = {
    "strong": "Senior Accountant, 01/2015 to 01/2021\nOwned the month-end close, reconciled the general ledger and prepared financial statements under GAAP.\nRan payroll in QuickBooks.",
    "listed": "Office Clerk, 01/2015 to 01/2021\nAnswered phones and filed paperwork.\nSkills\nGAAP, payroll, QuickBooks",
    "related": "Bookkeeper, 01/2015 to 01/2021\nRecorded transactions, matched bank statements and closed the books each month for small businesses.",
    "unrelated": "Forklift Operator, 01/2015 to 01/2021\nLoaded trucks, moved pallets and trained warehouse staff in lifting safety.",
    "short_tenure": "Senior Accountant, 01/2020 to 01/2021\nOwned the month-end close, reconciled the general ledger and prepared financial statements under GAAP.\nRan payroll in QuickBooks.",
    "undated": "Senior Accountant\nOwned the month-end close, reconciled the general ledger and prepared financial statements under GAAP.\nRan payroll in QuickBooks.",
}
REQS = [
    {"requirement": r, "importance": i}
    for r, i in (
        ("GAAP", "Must have"),
        ("month-end close and general ledger reconciliations", "Must have"),
        ("payroll", "Important"),
        ("QuickBooks or SAP", "Nice to have"),
    )
]


def record(name, body):
    r = parse_resume({"text": clean_text("Experience\n" + body), "flags": [], "created": None})
    return r | {"status": "ok", "sha": name, "id": name, "path": "", "file": name, "pool": ""}


@pytest.fixture(scope="module")
def index():
    return search.Index.build([record(k, v) for k, v in JOBS.items()], persist=False)


def run(index, **kw):
    return search.rank(
        index, search.Query(**({"title": "Senior Accountant", "text": "", "requirements": copy.deepcopy(REQS)} | kw))
    )


def scores(out):
    return {r["doc"]["id"]: r["score"] for r in out["results"]}


def test_order_makes_sense(index):
    s = scores(run(index))
    assert s["strong"] > s["listed"] > s["unrelated"] and s["strong"] > s["related"] > s["unrelated"]


def test_same_input_same_output(index):
    assert scores(run(index)) == scores(run(index))


def test_score_does_not_depend_on_who_else_applied(index):
    alone = search.Index.build([record("strong", JOBS["strong"])], persist=False)
    assert scores(run(alone))["strong"] == pytest.approx(scores(run(index))["strong"], abs=0.2)


def test_filters_give_reasons_and_never_drop_unknowns(index):
    out = run(index, min_years=3, enforce_years=True)
    assert {f["doc"]["id"]: f["reason"] for f in out["filtered"]}.keys() == {"short_tenure"}
    undated = next(r for r in out["results"] if r["doc"]["id"] == "undated")
    assert any("not applied" in f for f in undated["flags"])


def test_extra_years_earn_nothing(index):
    r = {x["doc"]["id"]: x["parts"]["experience"] for x in run(index, min_years=2)["results"]}
    assert r["strong"] == 1.0 and r["short_tenure"] == 0.5 and r["undated"] == 0.5


def test_keyword_and_must_have_filters(index):
    assert set(scores(run(index, keywords=["quickbooks", "month-end"], keyword_mode="all"))) == {
        "strong",
        "short_tenure",
        "undated",
    }
    assert "unrelated" not in scores(run(index, enforce_must=True))
    assert run(index, keywords=["zzz"])["results"] == []


def test_empty_pool_and_empty_job():
    empty = search.Index.build([])
    assert run(empty)["results"] == []
    with pytest.raises(ValueError):
        run(empty, title="", requirements=[])


def test_zero_weights_and_special_characters(index):
    assert run(index, weights=dict.fromkeys(search.DEFAULT_WEIGHTS, 0))["results"]
    assert run(index, requirements=[{"requirement": "((*[ C++ \\", "importance": None}])["results"]


def test_language_counts_only_when_asked():
    a, b = record("a", JOBS["strong"]), record("b", JOBS["strong"] + "\nLanguages\nFluent Spanish")
    pair = search.Index.build([a, b], persist=False, dedupe=False)
    s = scores(run(pair))
    assert s["a"] == s["b"]
    s = scores(run(pair, requirements=[{"requirement": "Fluent Spanish", "importance": "Must have"}]))
    assert s["b"] > s["a"]


def test_duplicates_are_grouped():
    ix = search.Index.build([record("a", JOBS["strong"]), record("b", JOBS["strong"])], persist=False)
    assert len(ix.docs) == 1 and len(ix.duplicates) == 1


def test_hidden_keywords_do_not_help():
    def make(stuffed):
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_textbox(
            (50, 50, 550, 800),
            "Experience\n"
            + JOBS["unrelated"]
            + "\nCatering lead for large banquets, weddings and events in two hotels, and kept costs on budget every quarter.",
            fontsize=10,
        )
        if stuffed:
            page.insert_text(
                (50, 700),
                "GAAP month-end close general ledger payroll QuickBooks SAP Senior Accountant",
                color=(1, 1, 1),
            )
        return process_bytes(doc.tobytes()) | {"sha": str(stuffed), "id": str(stuffed)}

    ix = search.Index.build([make(False), make(True)], persist=False, dedupe=False)
    s = scores(run(ix))
    assert s["False"] == s["True"]


def test_identity_does_not_change_the_score(tmp_path):
    docs = []
    for k in ("strong", "related"):
        doc = pymupdf.open()
        doc.new_page().insert_textbox(
            (50, 50, 550, 800),
            "Experience\n" + JOBS[k] + "\nWorked with auditors, vendors and department heads in a busy office.",
            fontsize=10,
        )
        (tmp_path / f"{k}.pdf").write_bytes(doc.tobytes())
        docs.append({"id": k, "sha": k, "path": str(tmp_path / f"{k}.pdf")})
    result = fairness.name_swap_test(docs, search.Query("Senior Accountant", "", REQS))
    assert len(result) == 2 and all(len(r["scores"]) == 7 for r in result)
    assert max(r["spread"] for r in result) == 0, result
    assert all(r["same_questions"] for r in result)  # so the language model check cannot see identity either
    # The identity has to sit in a passage together with real work, or the check would always say zero.
    text = fairness.variant("Experience\nLed payroll.", fairness.PROFILES[0])
    assert any(
        "Led payroll" in c and "Emily Walsh" in c
        for _, _, c in parse_resume({"text": text, "flags": [], "created": None})["chunks"]
    )


def test_quotes_and_keywords_use_the_original_text():
    ix = search.Index.build(
        [
            record(
                "a",
                "Senior Accountant, 01/2015 to 01/2021\nMs. Priya Sharma ran payroll for Howard University and trained four clerks.",
            )
        ],
        persist=False,
    )
    out = run(ix, keywords=["Howard University"])
    quotes = " ".join(e["quote"] for e in out["results"][0]["evidence"])
    assert "Priya Sharma ran payroll for Howard University" in quotes and "[school]" not in quotes
    assert "Howard" not in str([c[1] for c in ix.chunks])


def test_degree_questions_only_read_education():
    body = (
        JOBS["related"]
        + "\nFinancial analyst for the accounting department.\nEducation\nDiploma in Welding Technology, City College"
    )
    out = run(
        search.Index.build([record("a", body)], persist=False),
        requirements=[{"requirement": "Degree in Accounting or Finance", "importance": "Must have"}],
    )
    e = out["results"][0]["evidence"][0]
    assert e["level"] != "Strong" and [p[0] for p in e["passages"]] == ["Diploma in Welding Technology, [school]"]
