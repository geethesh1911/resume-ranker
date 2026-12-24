"""Finds the closest resumes, then scores each one against every requirement."""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace

import numpy as np

from ..ingestion.parse import EDU_LABELS
from ..ingestion.redact import LANGUAGES
from ..ingestion.store import VERSION, connect
from .evidence import (
    combine_semantic,
    cosine_to_unit,
    level_of,
    lexical,
    quote,
    stems,
    term_pattern,
)
from .jd import IMPORTANT, MUST, WEIGHTS
from .models import BM25, EMBED_MODEL, VECTOR_SIZE, embed, rerank

DEFAULT_WEIGHTS = {"requirements": 65, "role": 20, "experience": 10, "education": 5}
MIN_DEPTH = 30
MAX_PASSAGES = 5  # per requirement, for the optional language model check
_DEGREE = re.compile(r"\b(?:degree|diploma|bachelor'?s?|master'?s)\b", re.I)
_DEGREE_SECTIONS = ("education", "certifications", "summary")  # a job title is no evidence of a degree


@dataclass
class Index:
    """All readable, de-duplicated resumes in a pool."""

    docs: list[dict]
    unreadable: list[dict]
    duplicates: list[tuple[dict, dict]]  # (kept, dropped)
    chunks: list[tuple[str, str, str]] = field(default_factory=list)  # section, text to score, original text
    owner: np.ndarray = None  # which resume each chunk belongs to
    vectors: np.ndarray = None

    @classmethod
    def build(cls, records: list[dict], progress=None, persist: bool = True, dedupe: bool = True) -> Index:
        docs, unreadable, duplicates, seen = [], [], [], {}
        for r in records:
            if r["status"] != "ok":
                unreadable.append(r)
            elif dedupe and r["text_hash"] in seen:
                duplicates.append((seen[r["text_hash"]], r))
            else:
                seen[r["text_hash"]] = r
                docs.append(r)
        index = cls(docs, unreadable, duplicates)
        index.chunks = [tuple(c) for d in docs for c in d["chunks"]]
        index.owner = np.repeat(np.arange(len(docs)), [len(d["chunks"]) for d in docs])
        index.vectors = _saved_vectors(docs, progress) if persist else _embed_docs(docs, progress)
        return index


def _embed_docs(docs: list[dict], progress=None) -> np.ndarray:
    return embed([chunk[1] for d in docs for chunk in d["chunks"]], progress=progress)


def _saved_vectors(docs: list[dict], progress) -> np.ndarray:
    """Vectors for every chunk, computing only the ones that are not in the cache yet."""
    key, db = f"{EMBED_MODEL}|{VERSION}", connect()
    rows = db.execute("SELECT sha, data FROM vectors WHERE key=?", (key,))
    saved = {sha: np.frombuffer(data, np.float16).reshape(-1, VECTOR_SIZE) for sha, data in rows}
    missing = [d for d in docs if d["sha"] not in saved]
    new = _embed_docs(missing, progress).astype(np.float16)
    ends = np.cumsum([len(d["chunks"]) for d in missing], dtype=int)
    for d, vectors in zip(missing, np.split(new, ends[:-1])):
        saved[d["sha"]] = vectors
        db.execute("INSERT OR REPLACE INTO vectors VALUES(?,?,?)", (d["sha"], key, vectors.tobytes()))
    db.commit()
    db.close()
    if not docs:
        return np.zeros((0, VECTOR_SIZE), np.float32)
    return np.concatenate([saved[d["sha"]] for d in docs]).astype(np.float32)


@dataclass
class Query:
    title: str
    text: str
    requirements: list[dict]  # {requirement, importance}
    min_years: float = 0
    min_education: int = 0
    weights: dict = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    enforce_years: bool = False
    enforce_education: bool = False
    enforce_must: bool = False
    keywords: list[str] = field(default_factory=list)
    keyword_mode: str = "any"
    depth: int = 120  # candidates given full scoring


@dataclass
class _Need:
    """One requirement, with what is needed to score it."""

    name: str
    importance: str
    weight: float
    is_language: bool
    is_degree: bool
    stems: set[str]


def _needs(q: Query) -> list[_Need]:
    rows = [r for r in q.requirements if str(r.get("requirement") or "").strip()]
    if not rows:
        if not q.title.strip() and not q.text.strip():
            raise ValueError("Enter a job description, or at least one requirement.")
        rows = [{"requirement": (q.title or q.text)[:300], "importance": MUST}]
    needs = []
    for r in rows:
        name, importance = str(r["requirement"]).strip(), r.get("importance")
        importance = importance if importance in WEIGHTS else IMPORTANT  # an edited row can be left blank
        is_language = any(re.search(rf"\b{language}\b", name, re.I) for language in LANGUAGES)
        weight = WEIGHTS[importance]
        needs.append(_Need(name, importance, weight, is_language, bool(_DEGREE.search(name)), stems(name)))
    return needs


def _screen(doc: dict, q: Query, patterns) -> tuple[str, str]:
    """('' or reason to leave out, '' or note that a filter could not be checked)."""
    notes = []
    if q.enforce_years and q.min_years:
        if doc["years"] is None:
            notes.append("Experience unknown, so the minimum was not applied")
        elif doc["years"] + 0.25 < q.min_years:
            return f"{doc['years']:g} years of experience, below the {q.min_years:g} required", ""
    if q.enforce_education and q.min_education:
        if doc["education"] == 0:
            notes.append("Education not found, so the minimum was not applied")
        elif doc["education"] < q.min_education:
            return f"{EDU_LABELS[doc['education']]}, below the required {EDU_LABELS[q.min_education]}", ""
    if patterns:
        text = "\n".join(original for _, _, original in doc["chunks"])
        missing = [keyword for keyword, pattern in patterns if not pattern.search(text)]
        if (q.keyword_mode == "all" and missing) or len(missing) == len(patterns):
            return "Missing keyword: " + ", ".join(missing), ""
    return "", ". ".join(notes)


def _similarity(index: Index, q: Query, needs: list[_Need]) -> np.ndarray:
    """Chunks x (requirements, then role). Spoken languages count only when the job asks for one."""
    names = [n.name for n in needs]
    role = q.title.strip() or (q.title + ". " + "; ".join(names))[:1500]
    sims = index.vectors @ embed([*names, role], query=True).T
    is_language = np.array([section == "languages" for section, _, _ in index.chunks])
    ignored = [r for r, n in enumerate(needs) if not n.is_language] + [len(needs)]
    sims[np.ix_(is_language, ignored)] = -1
    return sims


def _closest(index: Index, q: Query, needs: list[_Need], eligible: list[int], best: np.ndarray) -> list[int]:
    """The resumes worth scoring in full, from meaning and keyword search combined by rank."""
    weight = np.array([n.weight for n in needs])
    by_meaning = best[eligible, :-1] @ weight / weight.sum() * 0.7 + best[eligible, -1] * 0.3
    texts = ["\n".join(c[1] for c in index.docs[i]["chunks"] if c[0] != "languages") for i in eligible]
    by_keyword = BM25(texts).scores(" ".join([q.title, *(n.name for n in needs)]))
    sha = [index.docs[i]["sha"] for i in eligible]  # breaks ties, never the file name or surname
    fused = np.zeros(len(eligible))
    for scores in (by_meaning, by_keyword):
        for position, j in enumerate(sorted(range(len(eligible)), key=lambda j: (-scores[j], sha[j]))):
            fused[j] += 1 / (60 + position)
    order = sorted(range(len(eligible)), key=lambda j: (-fused[j], sha[j]))
    return [eligible[j] for j in order[: max(q.depth, MIN_DEPTH)]]


@dataclass
class _Candidate:
    """Evidence found in one resume for one requirement, as (score, chunk number) pairs."""

    exact: tuple[float, int]
    shared_terms: tuple[float, int] = (0.0, 0)
    semantic: tuple[float, int] = (0.0, 0)
    nearest: list[int] = field(default_factory=list)


def _search_chunks(chunks: list[tuple], need: _Need, sims: np.ndarray) -> tuple[_Candidate, list[int]]:
    """Evidence that needs no model, and the chunks the reranker should read."""
    allowed = np.array([need.is_language or section != "languages" for section, _, _ in chunks])
    exact = lexical(need.name, [(c[0], c[1] if ok else "") for c, ok in zip(chunks, allowed)])
    shared = allowed * np.array([len(need.stems & stems(c[1])) for c in chunks]) / max(len(need.stems), 1)
    order = [int(k) for k in np.argsort(-(sims + 0.15 * shared), kind="stable")]
    found = _Candidate(exact)
    if len(need.stems) >= 3:  # same key terms, even if the sentence reads differently
        found.shared_terms = 0.6 * float(shared.max()), int(shared.argmax())
    readable = [k for k in order if allowed[k] and (not need.is_degree or chunks[k][0] in _DEGREE_SECTIONS)]
    found.nearest = readable[:MAX_PASSAGES]
    return found, [k for k in order[:3] if sims[k] > 0]


def _evidence(need: _Need, found: _Candidate, chunks: list[tuple], cosine: float) -> tuple[float, dict]:
    """The exact score for one requirement, and what people see about it."""
    semantic = combine_semantic(found.semantic[0], cosine), found.semantic[1]
    score, k = max(found.exact, semantic, found.shared_terms, key=lambda pair: pair[0])
    level = level_of(score)
    passages = []
    if level != "Strong":  # what the language model check may read: (identity-free text, original text)
        first = [k] if k >= 0 and (not need.is_degree or k in found.nearest) else []
        passages = [chunks[j][1:] for j in dict.fromkeys(first + found.nearest)][:MAX_PASSAGES]
    shown = level != "Not found"
    return score, {
        "requirement": need.name,
        "importance": need.importance,
        "score": round(score, 3),
        "level": level,
        "section": chunks[k][0] if shown else "",
        "quote": quote(chunks[k][2], need.name) if shown else "",
        "passages": passages,
    }


def _active_weights(q: Query) -> dict:
    asked = {
        "requirements": True,
        "role": bool(q.title.strip()),
        "experience": q.min_years > 0,
        "education": q.min_education > 0,
    }
    active = {part: q.weights.get(part, 0) for part, on in asked.items() if on}
    return active if sum(active.values()) > 0 else {"requirements": 1}


def _minimum_part(value: float | None, minimum: float) -> float:
    """Meeting the minimum earns full marks and more adds nothing, so age is not rewarded. Unknown is neutral."""
    return 0.5 if value is None else min(value / minimum, 1.0)


def total_score(active: dict, parts: dict) -> float:
    return round(100 * sum(active[k] * parts[k] for k in active) / sum(active.values()), 1)


def rank(index: Index, q: Query) -> dict:
    """Returns {results, filtered, pool, scored, active}. The same inputs always give the same order."""
    needs, active = _needs(q), _active_weights(q)
    patterns = [(k.strip(), term_pattern(k)) for k in q.keywords if k.strip()]
    filtered, notes = [], {}
    for i, doc in enumerate(index.docs):
        reason, note = _screen(doc, q, patterns)
        if reason:
            filtered.append({"doc": doc, "reason": reason})
        else:
            notes[i] = note
    out = {"results": [], "filtered": filtered, "pool": len(index.docs), "scored": 0, "active": active}
    if not notes:
        return out

    sims = _similarity(index, q, needs)
    best = np.full((len(index.docs), sims.shape[1]), -1.0, np.float32)
    np.maximum.at(best, index.owner, sims)
    shortlist = _closest(index, q, needs, list(notes), best)

    chunks, found, pairs, slots = {}, {}, [], []
    for i in shortlist:
        ids = np.flatnonzero(index.owner == i)
        chunks[i] = [index.chunks[j] for j in ids]
        for r, need in enumerate(needs):
            found[i, r], to_read = _search_chunks(chunks[i], need, sims[ids, r])
            pairs += [(need.name, chunks[i][k][1]) for k in to_read]
            slots += [(i, r, k) for k in to_read]
    for (i, r, k), score in zip(slots, rerank(pairs)):
        if score > found[i, r].semantic[0]:
            found[i, r] = replace(found[i, r], semantic=(float(score), k))

    weight = np.array([n.weight for n in needs])
    for i in shortlist:
        doc = index.docs[i]
        scored = [_evidence(n, found[i, r], chunks[i], float(best[i, r])) for r, n in enumerate(needs)]
        evidence = [e for _, e in scored]
        missing = [e["requirement"] for e in evidence if e["importance"] == MUST and e["level"] == "Not found"]
        if q.enforce_must and missing:
            filtered.append({"doc": doc, "reason": "No evidence found for: " + ", ".join(missing)})
            continue
        parts = {
            "requirements": float(np.dot([score for score, _ in scored], weight) / weight.sum()),
            "role": cosine_to_unit(float(best[i, -1])),
        }
        if "experience" in active:
            parts["experience"] = _minimum_part(doc["years"], q.min_years)
        if "education" in active:
            parts["education"] = _minimum_part(doc["education"] or None, q.min_education)
        out["results"].append(
            {
                "doc": doc,
                "score": total_score(active, parts),
                "parts": parts,
                "evidence": evidence,
                "missing": missing,
                "flags": doc["flags"] + ([notes[i]] if notes[i] else []),
            }
        )
    out["results"].sort(key=lambda row: (-row["score"], row["doc"]["sha"]))
    return out | {"scored": len(shortlist)}
