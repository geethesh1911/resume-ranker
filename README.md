# Resume ranker

Ranks PDF and Word resumes (.docx and .doc) against a job description, shows the top 15, and quotes the evidence behind every score. Everything runs on your own computer.

## Run it

Use Python 3.12, and keep the virtual environment in a short path on Windows.

```
uv venv --python 3.12 C:\venvs\ranker
uv pip install --python C:\venvs\ranker\Scripts\python.exe -r requirements.txt
C:\venvs\ranker\Scripts\python.exe -m streamlit run app.py
```

With an NVIDIA GPU, install torch first: `uv pip install --python C:\venvs\ranker\Scripts\python.exe torch --index-url https://download.pytorch.org/whl/cu126`. It also works without a GPU, only slower.

The first run downloads two small models (about 220 MB). Put resumes in `resumes/`, or upload them in the dashboard.

## How it works

See [ARCHITECTURE.md](ARCHITECTURE.md) for the diagram, the design decisions and the measured results.

```
PDF or Word -> text (OCR for scans, hidden text dropped) -> sections, years, education -> blinding -> passages
Job description -> editable checklist: must have / important / nice to have, minimum years, minimum education
Your filters -> keyword + meaning search picks the closest 120 -> each requirement scored against its best passages -> top 15
Optional: a local Ollama model writes a summary from the quoted evidence
```

| File | Job |
|---|---|
| `ranker/extract.py` | Reads PDFs, OCR, hidden-text check, picks the right reader |
| `ranker/word.py` | Reads .docx and .doc without needing Word |
| `ranker/parse.py` | Sections, years of experience, education, passages |
| `ranker/redact.py` | Removes identity details before any model runs |
| `ranker/jd.py` | Turns a job description into a checklist, flags exclusionary wording |
| `ranker/search.py` | Search, scoring and filters |
| `ranker/fairness.py` | Identity-swap check |
| `ranker/explain.py` | Optional local summaries |
| `ranker/store.py` | Cache in `.cache/index.db`, keyed by file content |

This is retrieval-augmented, with one deliberate limit: a language model never decides the order. Scores come from fixed models and visible arithmetic, so the same input always gives the same ranking.

## The score

| Part | Default weight | Rule |
|---|---|---|
| Evidence for requirements | 65 | Must have counts 3, Important 2, Nice to have 1. A skill used at work scores above one only listed, and a credential still in progress gets half |
| Similar roles held | 20 | How close the closest passage is to the role title |
| Minimum experience | 10 | Full marks at the minimum. More years add nothing |
| Minimum education | 5 | Full marks at the minimum. Higher degrees add nothing |

Experience and education count only when a minimum is set.

Each requirement is marked Strong, Partial, Weak or Not found, with a quote. Strong and Partial count as met.

If either experience or education cannot be read from the resume it scores as neutral, is never used to leave someone out, and is flagged.

## Bias safeguards

- Names, contact details, pronouns, age, marital status, nationality, school names, dates and identity-linked memberships are removed before scoring.
- Employment gaps, graduation years, extra years and school prestige are not used. Spoken languages count only if the job asks for one.
- Ties are broken by a file fingerprint, not by name.
- The job description is checked for wording that puts groups off or asks for age, gender or origin.
- The Fairness check view rescores the shortlist under seven identities.

These steps do not prove the tool is fair. Blinding cannot catch every clue, and a biased job description gives a biased ranking. Before real use, compare selection rates by group with voluntary self-reported data, have recruiters judge a sample, and ask legal counsel which hiring-AI rules apply to you.

## Tests

```
python -m pytest tests
python eval/evaluate.py
```

## Privacy

`resumes/` and `.cache/` contain personal data. Keep both out of version control and delete them when your retention period ends.
