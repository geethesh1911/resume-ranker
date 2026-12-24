"""Everything above the results: resumes, weights, job description, requirements and the Rank button."""

from __future__ import annotations

import hashlib
import json
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd
import streamlit as st

from ..ingestion import store
from ..ingestion.extract import extract
from ..ingestion.parse import EDU_LABELS
from ..ranking import search
from ..ranking.jd import IMPORTANT, MUST, NICE, parse_jd

DEFAULT_WANTED, MAX_WANTED = 15, 500
WORD_AND_PDF = ["pdf", "docx", "doc"]


@dataclass(frozen=True)
class Pool:
    folder: Path | None = None
    subfolders: tuple[str, ...] = ()


# ---------- sidebar ----------


def choose_resumes(default: Path) -> Pool:
    st.header("Resumes")
    if st.radio("Where are the resumes?", ["Folder", "Upload"], horizontal=True) == "Upload":
        files = st.file_uploader("PDF or Word resumes", type=WORD_AND_PDF, accept_multiple_files=True)
        return Pool(_save_uploads(files)) if files else Pool()

    path = st.text_input("Folder with PDF or Word files", str(default), help="Subfolders are included.")
    path = path.strip().strip('"')
    if not path:
        return Pool()
    folder = Path(path).expanduser().resolve()
    if not folder.is_dir():
        st.error("That folder does not exist.")
        return Pool()
    parts = [p.relative_to(folder).parts for p in store.list_resumes(folder)]
    names = sorted({p[0] for p in parts if len(p) > 1})
    chosen = []
    if names:
        chosen = st.multiselect(
            "Limit to these subfolders",
            names,
            placeholder="All subfolders",
            help="For example one folder per opening. The folder name never affects the score.",
        )
    return Pool(folder, tuple(chosen))


def _save_uploads(files) -> Path:
    if "upload_dir" not in st.session_state:
        st.session_state.upload_dir = tempfile.TemporaryDirectory(prefix="ranker_")  # deleted with the session
    folder, wanted = Path(st.session_state.upload_dir.name), set()
    for f in files:
        data, name = f.getvalue(), Path(f.name)
        path = folder / f"{name.stem[:60]}_{hashlib.sha256(data).hexdigest()[:6]}{name.suffix.lower()}"
        wanted.add(path)
        if not path.exists():
            path.write_bytes(data)
    for old in set(folder.iterdir()) - wanted:
        old.unlink()
    return folder


def choose_weights() -> dict:
    st.header("What counts")
    st.caption("Points are shared out in proportion. Experience and education count only if you set a minimum below.")
    labels = {
        "requirements": "Evidence for requirements",
        "role": "Similar roles held",
        "experience": "Meets minimum experience",
        "education": "Meets minimum education",
    }
    return {part: st.slider(label, 0, 100, search.DEFAULT_WEIGHTS[part], 5) for part, label in labels.items()}


# ---------- job description ----------


def enter_job_description(examples: Path) -> str:
    st.subheader("1. Job description")
    files = {p.stem: p for p in sorted(examples.glob("*.txt"))}
    left, right = st.columns([3, 1])
    with right:
        uploaded = st.file_uploader("Or upload it", type=[*WORD_AND_PDF, "txt"])
        example = st.selectbox("Or try an example", ["None", *files])
    preset = ""
    if uploaded:
        preset = _read_job_description(uploaded)
    elif example != "None":
        preset = files[example].read_text(encoding="utf-8")
    text = left.text_area("Paste the job description", preset, height=260, key="jd_" + _short_hash(preset))
    if not text.strip():
        st.info("Paste a job description, upload one, or pick an example to start.")
        st.stop()
    return text


def _read_job_description(uploaded) -> str:
    data = uploaded.getvalue()
    if uploaded.name.lower().endswith(".txt"):
        return data.decode("utf-8", errors="replace")
    found = extract(data)
    if not found["text"]:
        st.error(f"Could not read that job description: {found['reason']}.")
    return found["text"]


def _short_hash(text: str) -> str:
    return hashlib.md5(text.encode()).hexdigest()[:8]


def edit_requirements(jd_text: str, weights: dict) -> tuple[search.Query, int]:
    """The checklist and filters. Returns the query and how many candidates to show."""
    jd, key = parse_jd(jd_text), _short_hash(jd_text)  # a new job description resets the widgets below
    for warning in jd["warnings"]:
        st.warning(warning, icon=":material/balance:")

    st.subheader("2. Check the requirements")
    st.caption(
        "Drawn from the job description. Edit, add or delete rows. Must have counts three times as much as "
        "Nice to have, and Important twice as much."
    )
    title = st.text_input("Role", jd["title"], key=f"title_{key}")
    requirements = _requirements_table(jd["requirements"], key)

    c1, c2, c3 = st.columns(3)
    with c1:
        min_years = st.number_input("Minimum years of experience", 0, 40, int(jd["min_years"]), key=f"yrs_{key}")
        enforce_years = st.checkbox("Leave out below this", key=f"ey_{key}", disabled=not min_years)
    with c2:
        min_education = st.selectbox(
            "Minimum education",
            list(EDU_LABELS),
            int(jd["min_education"]),
            key=f"edu_{key}",
            format_func=lambda level: EDU_LABELS[level] if level else "No minimum",
        )
        enforce_education = st.checkbox("Leave out below this", key=f"ee_{key}", disabled=not min_education)
    with c3:
        keywords = st.text_input(
            "Only show resumes that mention",
            placeholder="CPA, QuickBooks",
            help="Separate with commas. Common abbreviations are matched too.",
        )
        mode = st.radio(
            "Keyword match",
            ["any", "all"],
            format_func=lambda m: f"{m.title()} of these",
            horizontal=True,
            label_visibility="collapsed",
        )
    enforce_must = st.checkbox("Leave out candidates with no evidence for a must-have")
    wanted = st.number_input(
        "How many candidates to show",
        1,
        MAX_WANTED,
        DEFAULT_WANTED,
        width=220,
        help=f"Any number from 1 to {MAX_WANTED}. Larger lists take longer to score.",
    )
    return search.Query(
        title=title,
        text=jd["text"],
        requirements=requirements,
        weights=weights,
        min_years=min_years,
        enforce_years=enforce_years and min_years > 0,
        min_education=min_education,
        enforce_education=enforce_education and min_education > 0,
        enforce_must=enforce_must,
        keyword_mode=mode,
        keywords=[w.strip() for w in keywords.split(",") if w.strip()],
        depth=max(120, 2 * wanted),  # room for candidates the must-have filter removes
    ), wanted


def _requirements_table(found: list[dict], key: str) -> list[dict]:
    table = st.data_editor(
        pd.DataFrame(found or [{"requirement": "", "importance": MUST}]),
        num_rows="dynamic",
        width="stretch",
        hide_index=True,
        key=f"req_{key}",
        column_config={
            "requirement": st.column_config.TextColumn(
                "Requirement", width="large", help='Use "or" when any one will do, such as "Tableau or Power BI".'
            ),
            "importance": st.column_config.SelectboxColumn(
                "Importance", options=[MUST, IMPORTANT, NICE], default=IMPORTANT, required=True
            ),
        },
    )
    rows = table.to_dict("records")
    rows = [r for r in rows if isinstance(r["requirement"], str) and r["requirement"].strip()]
    if not rows:
        st.warning("No requirements were found in the text. Add at least one row for useful results.")
    return rows


# ---------- ranking ----------


def signature(query: search.Query, pool: Pool) -> str:
    """Changes whenever a setting that affects the ranking changes."""
    settings = json.dumps([asdict(query), asdict(pool)], default=str, sort_keys=True)
    return hashlib.sha256(settings.encode()).hexdigest()


def rank_button(pool: Pool, query: search.Query, signature: str) -> None:
    clicked = st.button("Rank resumes", type="primary", disabled=pool.folder is None)
    if pool.folder is None:
        st.info("Choose a folder or upload resumes in the sidebar.")
    if not clicked:
        return
    if not store.list_resumes(pool.folder):
        st.error("There are no PDF or Word files in that folder.")
        return
    try:
        _read_new_files(pool.folder)
        with st.spinner("Scoring candidates"):
            index = _get_index(pool, _fingerprint(pool.folder))
            out = search.rank(index, query)
    except (ValueError, RuntimeError, OSError) as e:
        st.error(str(e))
        return
    st.session_state.run = {"out": out, "query": query, "index": index, "signature": signature}
    for old in ("fairness", "second"):
        st.session_state.pop(old, None)


def _read_new_files(folder: Path) -> None:
    if store.pending(folder):
        bar = st.progress(0.0, "Reading resumes")
        store.ingest_in_subprocess(
            folder, lambda done, total: bar.progress(done / total, f"Reading resumes: {done:,} of {total:,}")
        )
        bar.empty()


def _fingerprint(folder: Path) -> str:
    stats = [(str(p), p.stat()) for p in store.list_resumes(folder)]
    return hashlib.sha256(json.dumps([(p, s.st_size, s.st_mtime) for p, s in stats]).encode()).hexdigest()


@st.cache_resource(max_entries=4, show_spinner=False)
def _get_index(pool: Pool, fingerprint: str) -> search.Index:
    records = [r for r in store.load(pool.folder) if not pool.subfolders or r["pool"] in pool.subfolders]
    bar = st.progress(0.0, "Indexing resumes. This happens once per new resume.")
    index = search.Index.build(
        records, lambda done, total: bar.progress(done / total, f"Indexing resumes: {done:,} of {total:,} passages")
    )
    bar.empty()
    return index
