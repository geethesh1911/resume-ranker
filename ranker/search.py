"""Hybrid retrieval, then evidence-based scoring of every requirement."""
from __future__ import annotations

import re
import threading
from dataclasses import dataclass, field

import numpy as np

from .jd import WEIGHTS
from .parse import EDU_LABELS
from .redact import LANGUAGES
from .store import VERSION, connect

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
_lock = threading.Lock()        # one GPU, several browser sessions
_models: dict = {}

DEFAULT_WEIGHTS = {"requirements": 65, "role": 20, "experience": 10, "education": 5}
STRONG, PARTIAL, WEAK = 0.65, 0.35, 0.15
IDENTITY_NOTE = "Names, contact details, schools, dates and similar details are removed before scoring."

ALIASES = [set(g.split("|")) for g in (
    "javascript|js", "typescript|ts", "kubernetes|k8s", "machine learning|ml", "artificial intelligence|ai",
    "natural language processing|nlp", "amazon web services|aws", "google cloud platform|gcp|google cloud",
    "postgresql|postgres", "node.js|nodejs|node js", "react|reactjs|react.js", "continuous integration|ci/cd|ci cd",
    "user experience|ux", "user interface|ui", "search engine optimization|seo", "customer relationship management|crm",
    "enterprise resource planning|erp", "generally accepted accounting principles|gaap", "accounts payable|a/p|ap",
    "accounts receivable|a/r|ar", "human resources|hr", "human resources information system|hris",
    "profit and loss|p&l", "certified public accountant|cpa", "registered nurse|rn", "microsoft excel|ms excel|excel",
    "microsoft office|ms office", "business to business|b2b", "point of sale|pos", "quality assurance|qa",
    "key performance indicators|kpis|kpi", "electronic medical records|emr|ehr|electronic health records",
    "object oriented programming|oop", "c#|c sharp", ".net|dotnet|asp.net", "sql server|mssql|ms sql", "power bi|powerbi",
    "project management professional|pmp", "return on investment|roi", "talent acquisition|recruiting|recruitment",
)]
_STOP = set("a an and or the of in to for with on at by from as is are be using use other etc any all such like e.g experience "
            "knowledge skills skill ability strong good working plus our your you we will this that including related".split())
_NEGATED = re.compile(r"\b(?:no|not|never|without|lack(?:s|ing)?|don't|doesn't|zero)\b[^.,;\n]{0,25}$", re.I)


_NOT_YET = re.compile(r"\b(?:candidate|eligible|in progress|pending|pursuing|studying (?:for|towards?)|working towards?|"
                      r"preparing for|expected|aspiring|basic|beginner)\b", re.I)


def tokenize(text: str) -> list[str]:
    return [t.rstrip(".-/") for t in re.findall(r"\.?[a-z0-9][a-z0-9+#./&-]*", text.lower()) if t not in _STOP]


_DUTY_VERBS = set("lead handle support prepare manage administer ensure provide perform conduct maintain own assist help oversee "
                  "drive deliver develop create write work build run keep make take full various new".split())


def stems(text: str) -> set[str]:
    return {t[:6] for t in tokenize(text) if t not in _DUTY_VERBS}


def level_of(score: float) -> str:
    return "Strong" if score >= STRONG else "Partial" if score >= PARTIAL else "Weak" if score >= WEAK else "Not found"


def device() -> str:
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def _model(kind: str):
    with _lock:
        if kind not in _models:
            from sentence_transformers import CrossEncoder, SentenceTransformer
            _models[kind] = (SentenceTransformer(EMBED_MODEL, device=device()) if kind == "embed"
                             else CrossEncoder(RERANK_MODEL, device=device(), max_length=384))
        return _models[kind]


def embed(texts: list[str], query: bool = False, progress=None) -> np.ndarray:
    model, out, step = _model("embed"), [], 2048
    order = np.argsort([-len(t) for t in texts], kind="stable")     # similar lengths together: less padding
    for i in range(0, len(texts), step):
        batch = [(QUERY_PREFIX if query else "") + texts[j] for j in order[i:i + step]]
        with _lock:
            out.append(model.encode(batch, batch_size=64, normalize_embeddings=True, show_progress_bar=False))
        if progress:
            progress(min(i + step, len(texts)), len(texts))
    if not out:
        return np.zeros((0, 384), np.float32)
    result = np.empty((len(texts), out[0].shape[1]), np.float32)
    result[order] = np.vstack(out)
    return result


def rerank(pairs: list[tuple[str, str]]) -> np.ndarray:
    if not pairs:
        return np.zeros(0)
    model = _model("rerank")
    import torch
    with _lock:
        return np.asarray(model.predict(pairs, batch_size=64, show_progress_bar=False, activation_fn=torch.nn.Sigmoid()))


class BM25:
    def __init__(self, texts: list[str], k1: float = 1.4, b: float = 0.75):
        from scipy.sparse import csc_matrix
        from sklearn.feature_extraction.text import CountVectorizer
        self.vec = CountVectorizer(analyzer=tokenize)
        tf = self.vec.fit_transform(texts).tocoo()
        n, length = len(texts), np.asarray([len(tokenize(t)) for t in texts], np.float32)
        df = np.bincount(tf.col, minlength=tf.shape[1])
        idf = np.log(1 + (n - df + 0.5) / (df + 0.5))
        norm = k1 * (1 - b + b * length / max(length.mean(), 1))
        data = idf[tf.col] * tf.data * (k1 + 1) / (tf.data + norm[tf.row])
        self.m = csc_matrix((data, (tf.row, tf.col)), shape=tf.shape)

    def scores(self, query: str) -> np.ndarray:
        cols = [self.vec.vocabulary_[t] for t in set(tokenize(query)) if t in self.vec.vocabulary_]
        return np.asarray(self.m[:, cols].sum(axis=1)).ravel() if cols else np.zeros(self.m.shape[0])


@dataclass
class Index:
    """All readable, de-duplicated resumes in a pool."""
    docs: list[dict]
    unreadable: list[dict]
    duplicates: list[tuple[dict, dict]]          # (kept, dropped)
    chunks: list[tuple[str, str]] = field(default_factory=list)
    owner: np.ndarray = None
    vectors: np.ndarray = None

    @classmethod
    def build(cls, records: list[dict], progress=None, persist: bool = True, dedupe: bool = True) -> "Index":
        docs, unreadable, dups, seen = [], [], [], {}
        for r in records:
            if r["status"] != "ok":
                unreadable.append(r)
            elif dedupe and r["text_hash"] in seen:
                dups.append((seen[r["text_hash"]], r))
            else:
                seen[r["text_hash"]] = r
                docs.append(r)
        self = cls(docs, unreadable, dups)
        self.chunks = [tuple(c) for d in docs for c in d["chunks"]]
        self.owner = np.repeat(np.arange(len(docs)), [len(d["chunks"]) for d in docs])
        self.vectors = self._vectors(progress) if persist else embed([c[1] for c in self.chunks], progress=progress)
        return self

    def _vectors(self, progress) -> np.ndarray:
        key, db = f"{EMBED_MODEL}|{VERSION}", connect()
        cached = {s: np.frombuffer(b, np.float16) for s, b in db.execute("SELECT sha, data FROM vectors WHERE key=?", (key,))}
        missing = [d for d in self.docs if d["sha"] not in cached]
        if missing:
            new = embed([c[1] for d in missing for c in d["chunks"]], progress=progress).astype(np.float16)
            i = 0
            for d in missing:
                n = len(d["chunks"])
                cached[d["sha"]] = new[i:i + n].ravel()
                db.execute("INSERT OR REPLACE INTO vectors VALUES(?,?,?)", (d["sha"], key, new[i:i + n].tobytes()))
                i += n
            db.commit()
        db.close()
        if not self.docs:
            return np.zeros((0, 384), np.float32)
        return np.concatenate([cached[d["sha"]] for d in self.docs]).reshape(len(self.chunks), -1).astype(np.float32)


# ---------- evidence for one requirement ----------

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
    options = "|".join(sorted((re.escape(v).replace(r"\ ", r"[ \n-]+") for v in _variants(term)), key=len, reverse=True))
    return re.compile(rf"(?<![\w+#])(?:{options})(?:s|es)?(?![\w+#])", re.I)


def lexical(requirement: str, chunks: list[tuple[str, str]]) -> tuple[float, int]:
    """Exact mention of a short requirement. Shown in actual work beats a word in a skills list."""
    best, where = 0.0, -1
    for term in alternatives(requirement):
        if len(term.split()) > 4:
            continue
        pattern = term_pattern(term)
        for i, (section, text) in enumerate(chunks):
            hit = next((m for m in pattern.finditer(text) if not _NEGATED.search(text[max(0, m.start() - 40): m.start()])), None)
            if hit:
                around = text[max(0, hit.start() - 40): hit.end() + 30]
                score = 0.5 if _NOT_YET.search(around) else 1.0 if section in ("experience", "projects", "certifications", "education", "languages") else 0.8
                if score > best:
                    best, where = score, i
    return best, where


def quote(text: str, requirement: str, limit: int = 260) -> str:
    """The most relevant lines of a chunk, word for word."""
    lines = [l.strip(" -") for l in text.split("\n") if l.strip(" -")]
    terms = set(tokenize(requirement)) | {v for a in alternatives(requirement) for v in _variants(a)}
    rank = sorted(range(len(lines)), key=lambda i: (-sum(t in lines[i].lower() for t in terms), i))
    pick = lines[rank[0]] if lines else ""
    for i in rank[1:]:
        if len(pick) + len(lines[i]) + 3 > limit or len(pick) > 120:
            break
        pick += " … " + lines[i]
    return pick if len(pick) <= limit else pick[:limit].rsplit(" ", 1)[0] + "…"


# ---------- ranking ----------

@dataclass
class Query:
    title: str
    text: str
    requirements: list[dict]                     # {requirement, importance}
    min_years: float = 0
    min_education: int = 0
    weights: dict = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    enforce_years: bool = False
    enforce_education: bool = False
    enforce_must: bool = False
    keywords: list[str] = field(default_factory=list)
    keyword_mode: str = "any"
    depth: int = 120                             # candidates given full scoring


def _screen(doc: dict, q: Query, patterns) -> tuple[str, str]:
    """('' or reason to filter out, '' or note that a filter could not be checked)."""
    note = ""
    if q.enforce_years and q.min_years:
        if doc["years"] is None:
            note = "Experience unknown, so the minimum was not applied"
        elif doc["years"] + 0.25 < q.min_years:
            return f"{doc['years']:g} years of experience, below the {q.min_years:g} required", ""
    if q.enforce_education and q.min_education:
        if doc["education"] == 0:
            note = (note + ". " if note else "") + "Education not found, so the minimum was not applied"
        elif doc["education"] < q.min_education:
            return f"{EDU_LABELS[doc['education']]}, below the required {EDU_LABELS[q.min_education]}", ""
    if patterns:
        text = "\n".join(c[1] for c in doc["chunks"])
        missing = [k for k, p in patterns if not p.search(text)]
        if (q.keyword_mode == "all" and missing) or len(missing) == len(patterns):
            return "Missing keyword: " + ", ".join(missing), ""
    return "", note


def rank(index: Index, q: Query) -> dict:
    """Returns {results, filtered, pool, scored}. The same inputs always give the same order."""
    reqs = [r for r in q.requirements if str(r.get("requirement") or "").strip()]
    if not reqs and not q.title.strip() and not q.text.strip():
        raise ValueError("Enter a job description, or at least one requirement.")
    if not reqs:
        reqs = [{"requirement": (q.title or q.text)[:300], "importance": "Must have"}]
    names = [str(r["requirement"]).strip() for r in reqs]
    weight = np.array([WEIGHTS.get(r.get("importance"), 2.0) for r in reqs])

    patterns = [(k.strip(), term_pattern(k)) for k in q.keywords if k.strip()]
    filtered, notes, eligible = [], {}, []
    for i, d in enumerate(index.docs):
        reason, note = _screen(d, q, patterns)
        if reason:
            filtered.append({"doc": d, "reason": reason})
        else:
            eligible.append(i)
            notes[i] = note
    base = {"results": [], "filtered": filtered, "pool": len(index.docs), "scored": 0, "requirements": reqs}
    if not eligible:
        return base

    # Stage 1. Hybrid retrieval over the eligible resumes only.
    mask = np.isin(index.owner, eligible)
    chunk_ids = np.flatnonzero(mask)
    owner, local = index.owner[chunk_ids], np.array([index.chunks[i][0] == "languages" for i in chunk_ids])
    role_text = (q.title + ". " + "; ".join(names))[:1500]
    qv = embed(names + [q.title.strip() or role_text], query=True)
    sims = index.vectors[chunk_ids] @ qv.T                                  # chunks x (requirements + role)
    wants_language = [any(re.search(rf"\b{l}\b", n, re.I) for l in LANGUAGES) for n in names]
    for r, wanted in enumerate(wants_language):                              # languages count only when asked for
        if not wanted:
            sims[local, r] = -1
    sims[local, -1] = -1
    best = np.full((len(index.docs), sims.shape[1]), -1.0, np.float32)
    np.maximum.at(best, owner, sims)
    dense = best[:, :-1] @ weight / weight.sum() * 0.7 + best[:, -1] * 0.3
    texts = ["\n".join(c[1] for c in index.docs[i]["chunks"] if c[0] != "languages") for i in eligible]
    sparse = np.zeros(len(index.docs))
    sparse[eligible] = BM25(texts).scores(q.title + " " + " ".join(names))
    tie = [index.docs[i]["sha"] for i in eligible]                           # never by file name or surname
    fused = {i: 0.0 for i in eligible}
    for scores in (dense, sparse):
        order = sorted(range(len(eligible)), key=lambda j: (-scores[eligible[j]], tie[j]))
        for pos, j in enumerate(order):
            fused[eligible[j]] += 1 / (60 + pos)
    shortlist = sorted(eligible, key=lambda i: (-fused[i], index.docs[i]["sha"]))[: max(q.depth, 30)]

    # Stage 2. Score every requirement against its best evidence in every shortlisted resume.
    pairs, slots, lex, by_doc = [], [], {}, {}
    overlap: dict = {}
    wanted_stems = [stems(n) for n in names]
    for i in shortlist:
        by_doc[i] = np.flatnonzero(owner == i)
        chunks = [index.chunks[chunk_ids[k]] for k in by_doc[i]]
        chunk_stems = [stems(c[1]) for c in chunks]
        for r, name in enumerate(names):
            usable = [c if wants_language[r] or c[0] != "languages" else ("languages", "") for c in chunks]
            lex[i, r] = lexical(name, usable)
            allowed = np.array([wants_language[r] or c[0] != "languages" for c in chunks])
            shared = allowed * np.array([len(wanted_stems[r] & s) for s in chunk_stems]) / max(len(wanted_stems[r]), 1)
            if len(wanted_stems[r]) >= 3:                # same key terms, even if the sentence reads differently
                overlap[i, r] = (0.6 * float(shared.max()), int(shared.argmax()))
            for k in np.argsort(-(sims[by_doc[i], r] + 0.15 * shared), kind="stable")[:3]:
                if sims[by_doc[i][k], r] > 0:
                    pairs.append((name, chunks[k][1]))
                    slots.append((i, r, int(k)))
    semantic: dict = {}
    for (i, r, k), s in zip(slots, rerank(pairs)):
        if s > semantic.get((i, r), (-1, 0))[0]:
            semantic[i, r] = (float(s), k)

    total = sum(q.weights.values()) or 1
    parts_on = {"requirements": True, "role": bool(q.title.strip()), "experience": q.min_years > 0, "education": q.min_education > 0}
    active = {k: q.weights.get(k, 0) for k, on in parts_on.items() if on}
    if sum(active.values()) <= 0:
        active = {"requirements": total}
    norm = sum(active.values())

    results = []
    for i in shortlist:
        d, evidence, scores = index.docs[i], [], []
        chunks = [index.chunks[chunk_ids[k]] for k in by_doc[i]]
        for r, name in enumerate(names):
            (ls, lk), (ss, sk) = lex[i, r], semantic.get((i, r), (0.0, 0))
            cos = float(best[i, r])
            sem = combine_semantic(ss, cos)
            score, k = max([(ls, lk), (sem, sk), overlap.get((i, r), (0.0, 0))], key=lambda c: c[0])
            scores.append(score)
            level = level_of(score)
            evidence.append({"requirement": name, "importance": reqs[r].get("importance") or "Important", "score": round(score, 3),
                             "level": level, "section": chunks[k][0] if level != "Not found" else "",
                             "quote": quote(chunks[k][1], name) if level != "Not found" else ""})
        parts = {"requirements": float(np.dot(scores, weight) / weight.sum()), "role": cosine_to_unit(float(best[i, -1]))}
        # Meeting the minimum earns full marks. Extra years or degrees add nothing, so age is not rewarded.
        # Unknown values are neutral instead of zero.
        if "experience" in active:
            parts["experience"] = 0.5 if d["years"] is None else min(d["years"] / q.min_years, 1.0)
        if "education" in active:
            parts["education"] = 0.5 if d["education"] == 0 else min(d["education"] / q.min_education, 1.0)
        score = 100 * sum(active[k] * parts[k] for k in active) / norm
        missing = [e["requirement"] for e in evidence if e["importance"] == "Must have" and e["level"] == "Not found"]
        flags = d["flags"] + ([notes[i]] if notes[i] else [])
        row = {"doc": d, "score": round(score, 1), "parts": parts, "evidence": evidence, "missing": missing, "flags": flags}
        if q.enforce_must and missing:
            filtered.append({"doc": d, "reason": "No evidence found for: " + ", ".join(missing)})
        else:
            results.append(row)
    results.sort(key=lambda x: (-x["score"], x["doc"]["sha"]))
    return base | {"results": results, "scored": len(shortlist), "active": active}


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
