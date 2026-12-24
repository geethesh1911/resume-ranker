"""How strongly a passage shows one requirement."""

from __future__ import annotations

import re

import numpy as np

from .models import tokenize

STRONG, PARTIAL, WEAK = 0.65, 0.35, 0.15
PROVEN_SECTIONS = ("experience", "projects", "certifications", "education", "languages")  # more than a skills list

ALIASES = [
    set(g.split("|"))
    for g in (
        "javascript|js",
        "typescript|ts",
        "kubernetes|k8s",
        "machine learning|ml",
        "artificial intelligence|ai",
        "natural language processing|nlp",
        "amazon web services|aws",
        "google cloud platform|gcp|google cloud",
        "postgresql|postgres",
        "node.js|nodejs|node js",
        "react|reactjs|react.js",
        "continuous integration|ci/cd|ci cd",
        "user experience|ux",
        "user interface|ui",
        "search engine optimization|seo",
        "customer relationship management|crm",
        "enterprise resource planning|erp",
        "generally accepted accounting principles|gaap",
        "accounts payable|a/p|ap",
        "accounts receivable|a/r|ar",
        "human resources|hr",
        "human resources information system|hris",
        "profit and loss|p&l",
        "certified public accountant|cpa",
        "registered nurse|rn",
        "microsoft excel|ms excel|excel",
        "microsoft office|ms office",
        "business to business|b2b",
        "point of sale|pos",
        "quality assurance|qa",
        "key performance indicators|kpis|kpi",
        "electronic medical records|emr|ehr|electronic health records",
        "object oriented programming|oop",
        "c#|c sharp",
        ".net|dotnet|asp.net",
        "sql server|mssql|ms sql",
        "power bi|powerbi",
        "project management professional|pmp",
        "return on investment|roi",
        "talent acquisition|recruiting|recruitment",
        "computer numerical control|cnc",
        "bill of materials|bom",
        "geometric dimensioning and tolerancing|gd&t",
    )
]
_NEGATED = re.compile(r"\b(?:no|not|never|without|lack(?:s|ing)?|don't|doesn't|zero)\b[^.,;\n]{0,25}$", re.I)
_NOT_YET = re.compile(
    r"\b(?:candidate|eligible|in progress|pending|pursuing|studying (?:for|towards?)|working towards?|"
    r"preparing for|expected|aspiring|basic|beginner)\b",
    re.I,
)


_DUTY_VERBS = set(
    "lead handle support prepare manage administer ensure provide perform conduct maintain own assist help oversee "
    "drive deliver develop create write work build run keep make take full various new".split()
)


def stems(text: str) -> set[str]:
    return {t[:6] for t in tokenize(text) if t not in _DUTY_VERBS}


def level_of(score: float) -> str:
    return "Strong" if score >= STRONG else "Partial" if score >= PARTIAL else "Weak" if score >= WEAK else "Not found"


def _variants(term: str) -> set[str]:
    term = term.lower().strip()
    out = {term}
    for group in ALIASES:
        if term in group:
            out |= group
    return out


def alternatives(requirement: str) -> list[str]:
    """'Python or R' and 'tools such as Jira, Asana' are met by any one of the options."""
    m = re.search(r"\b(?:such as|e\.g\.?,?|like|including)\b:? (.+)$", requirement, re.I)
    text = m[1] if m else requirement
    if m or re.search(r"\bor\b", text, re.I):
        parts = [p.strip(" ().") for p in re.split(r",| or | and |/", text, flags=re.I)]
        parts = [re.sub(r"^(?:or|and|similar|other)\b ?.*", "", p, flags=re.I) for p in parts]
        return [p for p in parts if p] or [requirement]
    return [requirement]


def term_pattern(term: str) -> re.Pattern:
    options = "|".join(
        sorted((re.escape(v).replace(r"\ ", r"[ \n-]+") for v in _variants(term)), key=len, reverse=True)
    )
    return re.compile(rf"(?<![\w+#])(?:{options})(?:s|es)?(?![\w+#])", re.I)


def lexical(requirement: str, chunks: list[tuple[str, str]]) -> tuple[float, int]:
    """Exact mention of a short requirement. Shown in actual work beats a word in a skills list."""
    best, where = 0.0, -1
    for term in alternatives(requirement):
        if len(term.split()) > 4:
            continue
        pattern = term_pattern(term)
        for i, (section, text) in enumerate(chunks):
            hit = next(
                (m for m in pattern.finditer(text) if not _NEGATED.search(text[max(0, m.start() - 40) : m.start()])),
                None,
            )
            if hit:
                around = text[max(0, hit.start() - 40) : hit.end() + 30]
                score = 0.5 if _NOT_YET.search(around) else 1.0 if section in PROVEN_SECTIONS else 0.8
                if score > best:
                    best, where = score, i
    return best, where


def quote(text: str, requirement: str, limit: int = 260) -> str:
    """The most relevant lines of a chunk, word for word."""
    lines = [line.strip(" -") for line in text.split("\n") if line.strip(" -")]
    terms = set(tokenize(requirement)) | {v for a in alternatives(requirement) for v in _variants(a)}
    rank = sorted(range(len(lines)), key=lambda i: (-sum(t in lines[i].lower() for t in terms), i))
    pick = lines[rank[0]] if lines else ""
    for i in rank[1:]:
        if len(pick) + len(lines[i]) + 3 > limit or len(pick) > 120:
            break
        pick += " … " + lines[i]
    return pick if len(pick) <= limit else pick[:limit].rsplit(" ", 1)[0] + "…"


def cosine_to_unit(cos: float, low: float = 0.50, high: float = 0.80) -> float:
    return float(np.clip((cos - low) / (high - low), 0, 1))


def combine_semantic(cross: float, cos: float) -> float:
    """Meaning-based evidence, capped below an exact mention in actual work.

    The reranker's probabilities pile up near zero, although 0.02 already beats at least 90% of unrelated resumes in
    the sample data. Log-odds spread them out, so real but differently worded experience is not reported as missing.
    """
    p = min(max(cross, 1e-6), 1 - 1e-6)
    logit = float(np.log(p / (1 - p)))
    return min(0.95, 0.7 * float(np.clip((logit + 8) / 10, 0, 1)) + 0.3 * cosine_to_unit(cos))
