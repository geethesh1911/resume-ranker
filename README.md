# Resume ranker

Ranks PDF and Word resumes (.docx and .doc) against a job description, shows as many of the top candidates as you choose (15 by default), and quotes the evidence behind every score.

## Run it

Use Python 3.12. On Windows, keep the virtual environment in a short path.

```
uv venv --python 3.12 C:\venvs\ranker
uv pip install --python C:\venvs\ranker\Scripts\python.exe -r requirements.txt
C:\venvs\ranker\Scripts\python.exe -m streamlit run app.py
```

No GPU is needed. If you have an NVIDIA GPU, this makes scoring faster: `uv pip install --python C:\venvs\ranker\Scripts\python.exe torch --index-url https://download.pytorch.org/whl/cu126`.

The first run downloads two small models (about 220 MB). Put resumes in `resumes/`, or upload them in the dashboard.

## Connect a language model (optional)

Ranking works without one. A language model adds the check for borderline candidates and the written summaries.

Copy `.env.example` to `.env`, fill in what you use, and restart the app. Every provider that is set up appears in the **Language model** list.

| Provider | Setting |
|---|---|
| Groq | `GROQ_API_KEY` |
| Google AI Studio | `GEMINI_API_KEY` |
| Any other endpoint with an OpenAI-style API | `RANKER_LLM_URL`, `RANKER_LLM_MODEL`, `RANKER_LLM_KEY` |
| [Ollama](https://ollama.com) on your computer | None. It is found when it is running |

To choose other models, set `GROQ_MODELS` or `GEMINI_MODELS` to a list separated by commas.

## Project structure

```
app.py                      Starts the dashboard
resume_ranker/
  ingestion/                Files -> clean, structured resumes
    extract.py              PDF text, OCR for scans, hidden-text check
    word.py                 .docx and .doc, without needing Word
    parse.py                Sections, years of experience, education, passages
    redact.py               The identity-free copy used for scoring
    store.py                Cache in .cache/index.db, keyed by file content
  ranking/                  Resumes + job description -> scores
    jd.py                   Job description -> checklist, exclusionary wording
    models.py               The two local scoring models and keyword search
    evidence.py             How strongly a passage shows a requirement
    search.py               Search, scoring and filters
    fairness.py             Identity-swap check
  llm/                      Optional language model features
    client.py               Groq, Google AI Studio, Ollama or another endpoint
    judge.py                Check for borderline candidates
    summary.py              Written summary of one candidate
  dashboard/                The page: inputs.py and results.py
evaluation/                 Accuracy of the ranking and of language models
examples/job_descriptions/  Samples offered in the dashboard
tests/
```

## How it works

```
PDF or Word -> text -> sections, years, education -> passages (original for people, identity-free copy for scoring)
Job description -> editable checklist: must have / important / nice to have, minimum years, minimum education
Your filters -> keyword + meaning search picks the closest 120 -> each requirement scored against its best passages -> top N
Optional: a language model checks unclear evidence for borderline candidates, and the score is worked out again
```

Scores come from fixed models and visible arithmetic, so the same input always gives the same ranking. A language model never puts candidates in order.

### The score

| Part | Default weight | Rule |
|---|---|---|
| Evidence for requirements | 65 | Must have counts 3, Important 2, Nice to have 1. A skill used at work scores above one only listed, and a credential still in progress gets half |
| Similar roles held | 20 | How close the closest passage is to the role title |
| Minimum experience | 10 | Full marks at the minimum. More years add nothing |
| Minimum education | 5 | Full marks at the minimum. Higher degrees add nothing |

Experience and education count only when a minimum is set. If either cannot be read from the resume, it scores as neutral, is never used to leave someone out, and is flagged.

Each requirement is marked Strong, Partial, Weak or Not found, with a quote. Strong and Partial count as met.

### Checking borderline candidates

For a shortlist of 50, the best 25 go in on score alone and the next 50 are borderline. You can change both numbers. Candidates within one point of a cut are treated as borderline too.

For each unclear requirement, the model reads identity-free lines from the resume and answers Met, Partly met or Not shown. It has to name the line that shows it, so it cannot invent a quote. The requirement's new score is the average of its old score and the model's points (0.9, 0.5 or 0). For the top group the model only flags must-haves it finds no evidence for. Answers are saved, so repeat runs are identical.

## Fairness

You always see the original resume text, and so do keyword filters and written summaries. Scoring uses a separate copy that ignores identity details.

- Names, contact details, pronouns, age, marital status, nationality, school names, dates and identity-linked memberships do not affect the score.
- Employment gaps, extra years and higher degrees than required add nothing. Spoken languages count only if the job asks for one.
- Ties are broken by a file fingerprint, not by name.
- The job description is checked for wording that puts groups off or asks for age, gender or origin.
- The **Fairness check** view writes seven identities into the work history and education of the shortlisted resumes and scores them again. The score should not move.

These steps do not prove the tool is fair. It cannot recognise every clue to identity, and a biased job description gives a biased ranking. Keyword filters search the original text, so do not use them for names, schools or groups. Before real use, compare selection rates by group with voluntary self-reported data, have recruiters judge a sample, and ask legal counsel which hiring-AI rules apply to you.

## Development

```
uv pip install --python C:\venvs\ranker\Scripts\python.exe -r requirements-dev.txt
python -m pytest
python -m ruff check .
python -m ruff format .
python -m evaluation.ranking
python -m evaluation.language_models
```

`evaluation.ranking` needs sample resumes sorted into folders by occupation. `evaluation.language_models` compares every language model that is set up, or only the ones you name.

## Privacy

Reading and scoring happen on your own computer. The optional language model features send resume text to the provider you choose. `resumes/` and `.cache/` contain personal data. Keep both out of version control and delete them when your retention period ends.
