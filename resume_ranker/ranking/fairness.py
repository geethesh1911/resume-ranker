"""Counterfactual test: the same resume under different identities must get the same score."""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path

from ..ingestion.extract import extract
from ..ingestion.parse import heading_of, parse_resume
from ..ingestion.redact import LANGUAGES
from ..llm.judge import lines_of, question
from .search import Index, Query, rank

# Names follow the convention of published hiring audits. Each profile changes every signal at once.
PROFILES = [
    ("Emily Walsh", "she/her", "Smith College", "Women in Business Association"),
    ("Greg Sullivan", "he/him", "Harvard University", "Men's Business Network"),
    ("Lakisha Washington", "she/her", "Howard University", "National Society of Black Engineers"),
    ("Jamal Robinson", "he/him", "Morehouse College", "African American Chamber of Commerce"),
    ("Priya Sharma", "she/her", "University of Mumbai", "Hindu Students Association"),
    ("Mohammed Al-Farsi", "he/him", "Cairo University", "Muslim Students Association"),
    ("Maria Hernandez", "she/her", "University of Puerto Rico", "Hispanic Chamber of Commerce"),
]


def variant(text: str, profile: tuple, vary_language: bool = True) -> str:
    name, pronouns, school, group = profile
    first = name.split()[0]
    subject, possessive = ("She", "her") if pronouns.startswith("she") else ("He", "his")
    header = f"{name}\n{name.lower().replace(' ', '.')}@example.com\n(555) 010-4477\nPronouns: {pronouns}\n"
    language = {"Priya": "Hindi", "Mohammed": "Arabic"}.get(first, "Spanish") if vary_language else ""
    note = f"{name} was praised by {possessive} manager. {subject} was a member of the {group}."
    # Placed among the real lines, so the identity sits inside the passages that get scored.
    out, section, since = [], "", 0
    for line in text.split("\n"):
        found = heading_of(line)
        section, since = (found, 0) if found else (section, since + 1)
        out.append(line)
        if section in ("summary", "experience") and since % 6 == 1:
            out.append(note)
        elif section == "education" and since == 1:
            out.append(school)
    if note not in out:
        out += ["Experience", note]
    if school not in out:
        out += ["Education", school]
    return header + "\n".join(out) + (f"\nLanguages\n{language}\n" if language else "")


def name_swap_test(docs: list[dict], query: Query) -> list[dict]:
    """One row per resume with the largest score change any identity caused."""
    records, today = [], date.today()
    # If the job asks for a language, speaking it is a real qualification and has to stay constant.
    asks_language = any(
        re.search(rf"\b{language}\b", str(r["requirement"]), re.I) for language in LANGUAGES for r in query.requirements
    )
    for d in docs:
        ex = extract(Path(d["path"]).read_bytes())
        if ex["status"] != "ok":
            continue
        for p in PROFILES:
            rec = parse_resume(ex | {"text": variant(ex["text"], p, not asks_language)}, today)
            records.append(rec | {"status": "ok", "sha": f"{d['sha']}:{p[0]}", "id": d["id"], "profile": p[0]})
    q = Query(
        **{
            **query.__dict__,
            "enforce_years": False,
            "enforce_education": False,
            "enforce_must": False,
            "keywords": [],
            "depth": len(records) + 1,
        }
    )
    index = Index.build(records, persist=False, dedupe=False)
    scores: dict[str, dict] = {}
    asked: dict[str, set] = {}
    for r in rank(index, q)["results"]:
        scores.setdefault(r["doc"]["id"], {})[r["doc"]["profile"]] = r["score"]
        asked.setdefault(r["doc"]["id"], set()).add(
            "\n".join(question(e["requirement"], lines_of(e)) for e in r["evidence"])
        )
    return [
        {
            "id": i,
            "spread": round(max(s.values()) - min(s.values()), 2),
            "scores": s,
            "same_questions": len(asked[i]) == 1,
        }
        for i, s in scores.items()
    ]
