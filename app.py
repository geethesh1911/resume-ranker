"""Resume ranker dashboard. Run with: streamlit run app.py"""
from __future__ import annotations

import hashlib
import itertools
import json
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from ranker import explain, fairness, search, store
from ranker.extract import extract
from ranker.jd import IMPORTANT, MUST, NICE, parse_jd
from ranker.parse import EDU_LABELS

TOP_N = 15
ROOT = Path(__file__).resolve().parent
EXAMPLES = {p.stem.replace("-", " ").title(): p for p in sorted((ROOT / "eval" / "jds").glob("*.txt"))}

st.set_page_config(page_title="Resume ranker", page_icon=":material/fact_check:", layout="wide")


# ---------- resumes ----------

def upload_folder(files) -> Path:
    if "upload_dir" not in st.session_state:
        st.session_state.upload_dir = tempfile.TemporaryDirectory(prefix="ranker_")      # deleted with the session
    root = Path(st.session_state.upload_dir.name)
    wanted = set()
    for f in files:
        data = f.getvalue()
        name = f"{Path(f.name).stem[:60]}_{hashlib.sha256(data).hexdigest()[:6]}{Path(f.name).suffix.lower()}"
        wanted.add(name)
        if not (root / name).exists():
            (root / name).write_bytes(data)
    for old in root.iterdir():
        if old.name not in wanted:
            old.unlink()
    return root


@st.cache_resource(max_entries=4, show_spinner=False)
def get_index(folder: str, pools: tuple, fingerprint: str) -> search.Index:
    records = [r for r in store.load(Path(folder)) if not pools or r["pool"] in pools]
    bar = st.progress(0.0, "Indexing resumes. This happens once per new resume.")
    index = search.Index.build(records, lambda d, t: bar.progress(d / t, f"Indexing resumes: {d:,} of {t:,} passages"))
    bar.empty()
    return index


def read_new_files(folder: Path) -> None:
    if store.pending(folder):
        bar = st.progress(0.0, "Reading resumes")
        store.ingest_in_subprocess(folder, lambda d, t: bar.progress(d / t, f"Reading resumes: {d:,} of {t:,}"))
        bar.empty()


def fingerprint(folder: Path) -> str:
    items = []
    for p in store.list_resumes(folder):
        s = p.stat()
        items.append((str(p), s.st_size, s.st_mtime))
    return hashlib.sha256(json.dumps(items).encode()).hexdigest()


st.title("Resume ranker")
st.caption("Ranks resumes against a job description and shows the evidence behind every score. "
           + search.IDENTITY_NOTE + " A person should make every hiring decision.")

with st.sidebar:
    st.header("Resumes")
    source = st.radio("Where are the resumes?", ["Folder", "Upload"], horizontal=True)
    folder, pools = None, ()
    if source == "Folder":
        path = st.text_input("Folder with PDF or Word files", str(ROOT / "resumes"), help="Subfolders are included.")
        folder = Path(path.strip().strip('"')).expanduser().resolve() if path.strip() else None
        if folder and not folder.is_dir():
            st.error("That folder does not exist.")
            folder = None
        elif folder:
            subs = sorted({p.relative_to(folder).parts[0] for p in store.list_resumes(folder) if len(p.relative_to(folder).parts) > 1})
            if subs:
                pools = tuple(st.multiselect("Limit to these subfolders", subs, placeholder="All subfolders",
                                             help="For example one folder per opening. The folder name never affects the score."))
    else:
        files = st.file_uploader("PDF or Word resumes", type=["pdf", "docx", "doc"], accept_multiple_files=True)
        folder = upload_folder(files) if files else None

    st.header("What counts")
    st.caption("Points are shared out in proportion. Experience and education count only if you set a minimum below.")
    weights = {
        "requirements": st.slider("Evidence for requirements", 0, 100, search.DEFAULT_WEIGHTS["requirements"], 5),
        "role": st.slider("Similar roles held", 0, 100, search.DEFAULT_WEIGHTS["role"], 5),
        "experience": st.slider("Meets minimum experience", 0, 100, search.DEFAULT_WEIGHTS["experience"], 5),
        "education": st.slider("Meets minimum education", 0, 100, search.DEFAULT_WEIGHTS["education"], 5),
    }
    reveal = st.toggle("Show file names", False, help="Off by default, because file names often contain the candidate's name.")


# ---------- job description ----------

st.subheader("1. Job description")
left, right = st.columns([3, 1])
with right:
    jd_file = st.file_uploader("Or upload it", type=["pdf", "docx", "doc", "txt"])
    example = st.selectbox("Or try an example", ["None", *EXAMPLES])
preset = ""
if jd_file:
    data = jd_file.getvalue()
    if not jd_file.name.lower().endswith(".txt"):
        got = extract(data)
        preset = got["text"]
        if not preset:
            st.error(f"Could not read that job description: {got['reason']}.")
    else:
        preset = data.decode("utf-8", errors="replace")
elif example != "None":
    preset = EXAMPLES[example].read_text(encoding="utf-8")
with left:
    jd_text = st.text_area("Paste the job description", preset, height=260,
                           key="jd_" + hashlib.md5(preset.encode()).hexdigest()[:8])
jd = parse_jd(jd_text)
if not jd_text.strip():
    st.info("Paste a job description, upload one, or pick an example to start.")
    st.stop()
for w in jd["warnings"]:
    st.warning(w, icon=":material/balance:")

st.subheader("2. Check the requirements")
st.caption("Drawn from the job description. Edit, add or delete rows. Must have counts three times as much as Nice to have, and Important twice as much.")
k = hashlib.md5(jd_text.encode()).hexdigest()[:8]
title = st.text_input("Role", jd["title"], key=f"title_{k}")
table = st.data_editor(
    pd.DataFrame(jd["requirements"] or [{"requirement": "", "importance": MUST}]), num_rows="dynamic", width="stretch", hide_index=True, key=f"req_{k}",
    column_config={
        "requirement": st.column_config.TextColumn("Requirement", width="large", help='Use "or" when any one will do, such as "Tableau or Power BI".'),
        "importance": st.column_config.SelectboxColumn("Importance", options=[MUST, IMPORTANT, NICE], default=IMPORTANT, required=True),
    })
requirements = [r for r in table.to_dict("records") if isinstance(r["requirement"], str) and r["requirement"].strip()]
if not requirements:
    st.warning("No requirements were found in the text. Add at least one row for useful results.")

c1, c2, c3 = st.columns(3)
with c1:
    min_years = st.number_input("Minimum years of experience", 0, 40, int(jd["min_years"]), key=f"yrs_{k}")
    enforce_years = st.checkbox("Leave out below this", key=f"ey_{k}", disabled=not min_years)
with c2:
    min_edu = st.selectbox("Minimum education", list(EDU_LABELS), int(jd["min_education"]), key=f"edu_{k}",
                           format_func=lambda v: "No minimum" if v == 0 else EDU_LABELS[v])
    enforce_edu = st.checkbox("Leave out below this", key=f"ee_{k}", disabled=not min_edu)
with c3:
    keywords = st.text_input("Only show resumes that mention", placeholder="CPA, QuickBooks", help="Separate with commas. Common abbreviations are matched too.")
    mode = st.radio("Keyword match", ["any", "all"], format_func=lambda m: f"{m.title()} of these", horizontal=True, label_visibility="collapsed")
enforce_must = st.checkbox("Leave out candidates with no evidence for a must-have")

query = search.Query(title=title, text=jd["text"], requirements=requirements, min_years=min_years, min_education=min_edu,
                     weights=weights, enforce_years=enforce_years and min_years > 0, enforce_education=enforce_edu and min_edu > 0,
                     enforce_must=enforce_must, keywords=[w.strip() for w in keywords.split(",") if w.strip()], keyword_mode=mode)
signature = hashlib.sha256(json.dumps([query.__dict__, str(folder), pools], default=str, sort_keys=True).encode()).hexdigest()

if st.button("Rank resumes", type="primary", disabled=folder is None):
    try:
        if not store.list_resumes(folder):
            st.error("There are no PDF or Word files in that folder.")
        else:
            read_new_files(folder)
            with st.spinner("Scoring candidates"):
                index = get_index(str(folder), pools, fingerprint(folder))
                st.session_state.run = {"out": search.rank(index, query), "sig": signature, "query": query,
                                        "unreadable": index.unreadable, "duplicates": index.duplicates}
                st.session_state.pop("fair", None)
    except (ValueError, RuntimeError, OSError) as e:
        st.error(str(e))
if folder is None:
    st.info("Choose a folder or upload resumes in the sidebar.")


# ---------- results ----------

run = st.session_state.get("run")
if not run:
    st.stop()
out, q = run["out"], run["query"]
label = lambda d: d["file"] if reveal else d["id"]
st.divider()
st.subheader(f"3. Top {TOP_N}")
if run["sig"] != signature:
    st.warning("The settings have changed since this ranking. Select Rank resumes to update it.")
if not out["results"]:
    st.warning("No resume passed the filters. Choose Left out below to see why.")
top = out["results"][:TOP_N]


def frame(rows) -> pd.DataFrame:
    data = []
    for n, r in enumerate(rows, 1):
        d, musts = r["doc"], [e for e in r["evidence"] if e["importance"] == MUST]
        strong = sorted((e for e in r["evidence"] if e["level"] == "Strong"), key=lambda e: -e["score"])
        data.append({
            "Rank": n, "Candidate": label(d), "Match": r["score"],
            "Must-haves": f"{sum(e['level'] in ('Strong', 'Partial') for e in musts)} of {len(musts)}" if musts else "None set",
            "Experience": f"{d['years']:g} yrs" if d["years"] is not None else "Unknown", "Education": EDU_LABELS[d["education"]],
            "Strongest evidence": ", ".join(e["requirement"] for e in strong[:3]) or "None",
            "No evidence for": ", ".join(e["requirement"] for e in r["evidence"] if e["level"] == "Not found") or "Nothing",
            "Check by hand": "; ".join(r["flags"]) or "Nothing",
        })
    return pd.DataFrame(data)


def show_rows(rows: list[dict]) -> None:
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    else:
        st.caption("None.")


# A keyed selector, because st.tabs can jump back to the first tab when the page reruns.
VIEWS = ["Shortlist", "Evidence", "Left out", "Fairness check"]
view = st.segmented_control("View", VIEWS, default=VIEWS[0], key="view", label_visibility="collapsed") or VIEWS[0]
if view == "Shortlist":
    if top:
        st.caption(f"{out['pool']:,} resumes in the pool, {out['pool'] - len(out['filtered']):,} passed the filters, and the {out['scored']} closest were scored in full. "
                   "Scores a few points apart are effectively level.")
        df = frame(top)
        st.dataframe(df, hide_index=True, width="stretch", height=38 + 35 * len(df), column_config={
            "Rank": st.column_config.NumberColumn(width="small"),
            "Match": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f", help="0 to 100. How well the resume shows what this job asks for."),
        })
        # A leading apostrophe stops spreadsheet programs from running text such as =cmd() as a formula.
        safe = df.map(lambda v: "'" + v if isinstance(v, str) and v[:1] in "=+-@" else v)
        st.download_button("Download as CSV", safe.to_csv(index=False).encode("utf-8-sig"), "shortlist.csv", "text/csv")

if view == "Evidence":
    if top:
        pick = st.selectbox("Candidate", range(len(top)), format_func=lambda i: f"{i + 1}. {label(top[i]['doc'])} ({top[i]['score']})")
        row = top[pick]
        names = {"requirements": "Requirements", "role": "Similar roles", "experience": "Experience", "education": "Education"}
        for col, part in zip(st.columns(len(out["active"])), out["active"]):
            col.metric(names[part], f"{100 * row['parts'][part]:.0f}%")
        for f in row["flags"]:
            st.warning(f)
        st.dataframe(pd.DataFrame([{"Requirement": e["requirement"], "Importance": e["importance"], "Evidence": e["level"], "Score": e["score"],
                                    "Found in": e["section"].title(), "Quote from the resume": e["quote"]} for e in row["evidence"]]),
                     hide_index=True, width="stretch",
                     column_config={"Quote from the resume": st.column_config.TextColumn(width="large"),
                                    "Score": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f")})
        st.caption("Strong and Partial count as met. Weak means a loose or indirect mention. Not found means the resume shows no evidence, "
                   "although the candidate may still have the skill.")
        a, b = st.columns([1, 3])
        original = Path(row["doc"]["path"])
        if original.exists():
            a.download_button("Original file", original.read_bytes(), f"{label(row['doc']).removesuffix(original.suffix)}{original.suffix}",
                              "application/octet-stream",
                              help="The original is not blinded.")
        models = explain.local_models()
        if models:
            with b.popover("Write a summary"):
                st.caption("Uses a language model on this computer. It does not affect the ranking.")
                model = st.selectbox("Model", models)
                if st.button("Write summary"):
                    try:
                        words = explain.stream_summary(model, q.title, row)
                        with st.spinner("Loading the model. The first summary can take a minute."):
                            first = next(words, "")
                        st.write_stream(itertools.chain([first], words))
                    except Exception as e:
                        st.error(f"The local model could not finish: {e}")

if view == "Left out":
    st.markdown("**Could not be read.** These need a person to look at them.")
    unread = [{"File": r["file"], "Reason": r["reason"]} for r in run["unreadable"]]
    show_rows(unread)
    st.markdown("**Left out by your filters**")
    dropped = [{"Candidate": label(f["doc"]), "Reason": f["reason"]} for f in out["filtered"]]
    show_rows(dropped)
    st.markdown("**Duplicates.** Same text as another file, so counted once.")
    dup = [{"Duplicate": label(b), "Same as": label(a)} for a, b in run["duplicates"]]
    show_rows(dup)

if view == "Fairness check":
    st.write("Rewrites each shortlisted resume under seven identities, changing the name, pronouns, school, languages and memberships, "
             "then scores every version again. The score should not move.")
    if top and st.button("Run the check"):
        with st.spinner("Scoring the rewritten resumes"):
            st.session_state.fair = fairness.name_swap_test([r["doc"] for r in top], q)
    fair = st.session_state.get("fair")
    if fair:
        worst = max(f["spread"] for f in fair)
        (st.success if worst <= 1 else st.error)(f"Largest score change caused by identity: {worst:g} points out of 100.")
        files = {r["doc"]["id"]: label(r["doc"]) for r in top}
        st.dataframe(pd.DataFrame([{"Candidate": files.get(f["id"], f["id"]), "Largest change": f["spread"], **f["scores"]} for f in fair]),
                     hide_index=True, width="stretch")
    st.caption("This checks direct identity signals only. It cannot show whether the job description itself, or past career opportunities, favour one group. "
               "For that, compare selection rates by group using voluntary self-reported data.")
