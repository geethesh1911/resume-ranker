"""The ranked candidates, the evidence behind them, and the checks."""

from __future__ import annotations

import random
from pathlib import Path

import pandas as pd
import streamlit as st

from ..ingestion.parse import EDU_LABELS
from ..llm import client, judge, summary
from ..ranking import fairness
from ..ranking.jd import IMPORTANT, MUST, NICE

SPOT_CHECK = 20
YEARS = "Experience (years)"
FAIRNESS_MAX = 50  # the check rescores seven copies of every resume
PARTS = {"requirements": "Requirements", "role": "Similar roles", "experience": "Experience", "education": "Education"}


def _numbered(labels: list[str]) -> dict[str, str]:
    """Labels in order, lowest first, as "3. Bachelor's". Without the number, tables would sort them alphabetically."""
    return {label: f"{n}. {label}" for n, label in enumerate(labels)}


EDUCATION = _numbered([EDU_LABELS[level] for level in sorted(EDU_LABELS)])
IMPORTANCE = _numbered([NICE, IMPORTANT, MUST])
LEVELS = _numbered(["Not found", "Weak", "Partial", "Strong"])
CHECKS = _numbered(["Not needed", *(judge.LABELS[verdict] for verdict in ("not_shown", "partly", "met"))])


def show(run: dict, wanted: int, is_current: bool) -> None:
    out = run["out"]
    st.divider()
    st.subheader(f"3. Top {wanted}")
    if not is_current:
        st.warning("The settings have changed since this ranking. Select Rank resumes to update it.")
    if not out["results"]:
        st.warning("No resume passed the filters. Choose Left out below to see why.")
    models = client.available()
    if is_current and len(out["results"]) > wanted:
        _second_stage_form(out, wanted, models)
    second = st.session_state.get("second")
    if not is_current or (second and second["wanted"] != wanted):
        second = None
    top = (second or out)["results"][:wanted]
    if second:
        chosen, borderline = len(top) - second["safe"], len(second["results"]) - second["safe"]
        st.success(
            f"{second['safe']} candidates are in on score alone, and {chosen} were chosen from {borderline} "
            f"borderline candidates after {second['checked']:,} checks by {second['model']}."
        )

    views = {
        "Shortlist": lambda: _shortlist(out, top, short=is_current and len(top) < wanted),
        "Evidence": lambda: _evidence(run, top, models, checked=bool(second)),
        "Left out": lambda: _left_out(run, second, wanted),
        "Fairness check": lambda: _fairness(run["query"], top),
    }
    # A keyed selector, because st.tabs can jump back to the first tab when the page reruns.
    view = st.segmented_control("View", list(views), default="Shortlist", key="view", label_visibility="collapsed")
    views[view or "Shortlist"]()


def _second_stage_form(out: dict, wanted: int, models: list[client.Model]) -> None:
    with st.expander("Check borderline candidates with a language model", icon=":material/fact_check:"):
        st.write(
            "The best scores are shortlisted first. For the borderline group, the model checks each unclear requirement "
            "against the resume, the score is worked out again, and the best of them fill the remaining places."
        )
        if not models:
            st.info(
                "No language model is set up. Add a Groq or Google AI Studio key to the .env file, or start Ollama."
            )
            return
        c1, c2, c3 = st.columns(3)
        safe, pool = judge.default_sizes(wanted)
        safe = c1.number_input("Shortlist on score alone", 0, wanted, safe, key=f"safe_{wanted}")
        pool = c2.number_input("Candidates to consider", wanted, 2 * wanted, pool, key=f"pool_{wanted}")
        model = c3.selectbox("Language model", models, format_func=lambda m: m.label, key="judge_model")
        st.caption(
            "Several questions are asked per candidate. Answers are saved, so repeat runs are quick and identical."
        )
        if not st.button("Check borderline candidates"):
            return
        bar = st.progress(0.0, "Starting the model")
        try:
            done = judge.shortlist(
                out,
                model,
                wanted,
                safe,
                pool,
                lambda done, total: bar.progress(done / total, f"Checked {done:,} of {total:,} requirements"),
            )
            st.session_state.second = done | {"wanted": wanted, "model": model.label}
        except client.Unavailable as e:
            st.error(f"{e}. Answers so far are saved. The shortlist below still uses the score alone.")
        bar.empty()


def _table(rows: list[dict], column_config: dict | None = None, **options) -> None:
    """Keep numbers as numbers and unknown ones as None, so that sorting a column works."""
    if rows:
        config = {YEARS: st.column_config.NumberColumn(format="%g")} | (column_config or {})
        frame = _frame(rows)
        st.dataframe(frame, hide_index=True, width="stretch", placeholder="Unknown", column_config=config, **options)
    else:
        st.caption("None.")


def _frame(rows: list[dict]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    return frame.astype({YEARS: "float64"}) if YEARS in frame else frame  # stays a number if every value is unknown


def _background(doc: dict) -> dict:
    return {YEARS: doc["years"], "Education": EDUCATION[EDU_LABELS[doc["education"]]]}


def _csv(rows: list[dict]) -> bytes:
    # A leading apostrophe stops spreadsheet programs from running text such as =cmd() as a formula.
    frame = _frame(rows).map(lambda v: "'" + v if isinstance(v, str) and v[:1] in "=+-@" else v)
    return frame.to_csv(index=False).encode("utf-8-sig")


# ---------- views ----------


def _shortlist(out: dict, top: list[dict], short: bool) -> None:
    if not top:
        return
    st.caption(
        f"{out['pool']:,} resumes in the pool, {out['pool'] - len(out['filtered']):,} passed the filters, and the "
        f"{out['scored']} closest were scored in full. Scores a few points apart are effectively level."
    )
    if short:
        st.caption(f"Only {len(top)} candidates are available to show.")
    rows = [_shortlist_row(rank, row) for rank, row in enumerate(top, 1)]
    match = st.column_config.ProgressColumn(
        min_value=0, max_value=100, format="%.1f", help="0 to 100. How well the resume shows what this job asks for."
    )
    columns = {"Rank": st.column_config.NumberColumn(width="small"), "Match": match}
    _table(rows, height=38 + 35 * min(len(rows), 25), column_config=columns)
    st.download_button("Download as CSV", _csv(rows), "shortlist.csv", "text/csv")


def _shortlist_row(rank: int, row: dict) -> dict:
    doc, evidence = row["doc"], row["evidence"]
    musts = [e["level"] in ("Strong", "Partial") for e in evidence if e["importance"] == MUST]
    strong = sorted((e for e in evidence if e["level"] == "Strong"), key=lambda e: -e["score"])
    absent = [e["requirement"] for e in evidence if e["level"] == "Not found"]
    checked = {"Chosen by": row["group"], "Score before": row["first_score"]} if "group" in row else {}
    return {
        "Rank": rank,
        "Candidate": doc["file"],
        "Match": row["score"],
        **checked,
        **({f"Must-haves met (of {len(musts)})": sum(musts)} if musts else {}),
        **_background(doc),
        "Strongest evidence": ", ".join(e["requirement"] for e in strong[:3]) or "None",
        "No evidence for": ", ".join(absent) or "Nothing",
        "Check by hand": "; ".join(row["flags"]) or "Nothing",
    }


def _evidence(run: dict, top: list[dict], models: list[client.Model], checked: bool) -> None:
    if not top:
        return
    labels = [f"{n}. {row['doc']['file']} ({row['score']})" for n, row in enumerate(top, 1)]
    row = top[st.selectbox("Candidate", range(len(top)), format_func=labels.__getitem__)]
    active = run["out"]["active"]
    for column, part in zip(st.columns(len(active)), active):
        column.metric(PARTS[part], f"{100 * row['parts'][part]:.0f}%")
    for flag in row["flags"]:
        st.warning(flag)
    rows = [
        {
            "Requirement": e["requirement"],
            "Importance": IMPORTANCE[e["importance"]],
            "Evidence": LEVELS[e["level"]],
            "Score": e["score"],
            **({"Model check": CHECKS[e.get("check", "Not needed")]} if checked else {}),
            "Found in": e["section"].title(),
            "Quote from the resume": e["quote"],
        }
        for e in row["evidence"]
    ]
    _table(
        rows,
        column_config={
            "Quote from the resume": st.column_config.TextColumn(width="large"),
            "Score": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f"),
        },
    )
    st.caption(
        "Strong and Partial count as met. Weak means a loose or indirect mention. Not found means the resume shows no "
        "evidence, although the candidate may still have the skill."
    )
    left, right = st.columns([1, 3])
    original = Path(row["doc"]["path"])
    if original.exists():
        left.download_button("Original file", original.read_bytes(), original.name, "application/octet-stream")
    if models:
        with right.popover("Write a summary"):
            _summary_form(run["query"].title, row, models)


def _summary_form(title: str, row: dict, models: list[client.Model]) -> None:
    st.caption("Written by a language model from the evidence above. It does not affect the ranking.")
    model = st.selectbox("Model", models, format_func=lambda m: m.label)
    if not st.button("Write summary"):
        return
    try:
        with st.spinner("Writing the summary"):
            text = summary.write_summary(model, title, row)
    except client.Unavailable as e:
        st.error(str(e))
        return
    st.write(text or "The model returned an empty answer. Try again or choose another model.")


def _left_out(run: dict, second: dict | None, wanted: int) -> None:
    out, index = run["out"], run["index"]
    st.markdown("**Could not be read.** These need a person to look at them.")
    _table([{"File": r["file"], "Reason": r["reason"]} for r in index.unreadable])
    st.markdown("**Left out by your filters**")
    _table([{"Candidate": f["doc"]["file"], "Reason": f["reason"], **_background(f["doc"])} for f in out["filtered"]])
    if second:
        st.markdown("**Considered, but not shortlisted.** Look at the ones just below the cut.")
        rest = second["results"][wanted:]
        _table([{"Candidate": r["doc"]["file"], "Match": r["score"], "Score before": r["first_score"]} for r in rest])
        _spot_check(run, second)
    st.markdown("**Duplicates.** Same text as another file, so counted once.")
    _table([{"Duplicate": dropped["file"], "Same as": kept["file"]} for kept, dropped in index.duplicates])


def _spot_check(run: dict, second: dict) -> None:
    seen = {r["doc"]["sha"] for r in [*second["results"], *run["out"]["filtered"]]}
    unseen = [d for d in run["index"].docs if d["sha"] not in seen]
    sample = random.Random(run["signature"]).sample(unseen, min(SPOT_CHECK, len(unseen)))
    st.markdown(
        f"**Spot check.** {len(sample)} random resumes out of the {len(unseen):,} that were never considered. "
        "If you find good candidates here, consider more candidates."
    )
    _table([{"Candidate": d["file"], **_background(d)} for d in sample])


def _fairness(query, top: list[dict]) -> None:
    st.write(
        "Rewrites each shortlisted resume under seven identities, changing the name, pronouns, school, languages and "
        "memberships, then scores every version again. The score should not move."
    )
    if len(top) > FAIRNESS_MAX:
        st.caption(f"Checks the first {FAIRNESS_MAX} candidates.")
    checked = [r["doc"] for r in top[:FAIRNESS_MAX]]
    ids = [doc["id"] for doc in checked]
    if top and st.button("Run the check"):
        with st.spinner("Scoring the rewritten resumes"):
            st.session_state.fairness = ids, fairness.name_swap_test(checked, query)
    checked_ids, found = st.session_state.get("fairness", ([], []))
    if found and checked_ids != ids:
        st.info("The shortlist has changed since the last check. Run it again.")
    elif found:
        worst = max(f["spread"] for f in found)
        show = st.success if worst <= 1 else st.error
        show(f"Largest score change caused by identity: {worst:g} points out of 100.")
        if all(f["same_questions"] for f in found):
            st.success("The language model check would read exactly the same text for every identity.")
        else:
            st.error("The language model check would read different text for some identities.")
        files = {r["doc"]["id"]: r["doc"]["file"] for r in top}
        _table([{"Candidate": files[f["id"]], "Largest change": f["spread"], **f["scores"]} for f in found])
    st.caption(
        "This checks direct identity signals only. It cannot show whether the job description itself, or past career "
        "opportunities, favour one group. For that, compare selection rates by group using voluntary self-reported data."
    )
