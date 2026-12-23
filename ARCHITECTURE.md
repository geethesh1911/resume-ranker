# Architecture

The ranker compares each resume with the requirements in a job description, scores the evidence it finds, and shows the top 15 with quotes. It runs on one computer. Resumes are not sent to any outside service.

```mermaid
flowchart TD
    subgraph Indexing["Indexing: once per resume, then cached"]
        A[PDF and Word resumes] --> B["Extract text: PyMuPDF or Word reader, OCR for scans, hidden text dropped"]
        B --> C["Parse: sections, years of experience, education"]
        C --> D["Blind: remove names, contacts, dates, schools and similar"]
        D --> E["Split into passages of about 50 words"]
        E --> F["Embed: bge-small-en-v1.5"]
        F --> G[("SQLite cache")]
    end

    subgraph Input["Hiring team input"]
        H[Job description] --> I["Editable checklist: must have, important, nice to have"]
        J["Filters: experience, education, keywords"]
    end

    subgraph Ranking["Ranking: every search"]
        K["Apply filters"] --> L["Hybrid search: BM25 + embeddings, best 120"]
        L --> M["Score each requirement against its closest passages"]
        M --> N["Weighted score"]
    end

    G --> K
    J --> K
    I --> L
    I --> M
    N --> O["Dashboard: top 15, evidence, left out, fairness check"]
    O -.-> P["Optional local summary (Ollama), never affects the order"]
```

## 1. Indexing

| Step | What happens | Why |
|---|---|---|
| Extract | PyMuPDF reads PDFs, and `ranker/word.py` reads .docx and .doc files directly. Scans go through RapidOCR. Text a reader cannot see is dropped. | Scans still get read, and white-on-white keyword stuffing earns nothing. |
| Parse | Finds sections, merges overlapping jobs into years of experience, and reads the highest education level. | These feed the filters and the score. Values that cannot be read are marked unknown. |
| Blind | Removes identity details before any model sees the text. | A model cannot react to a name it never receives. |
| Passages | Splits text into pieces of about 50 words that keep their section. | A short passage gives a precise match and a readable quote. |
| Cache | Stores results by file content in `.cache/index.db`. | Unchanged resumes are not processed again, and exact duplicates are caught. |

Extraction runs in a separate process because PyMuPDF is not thread-safe. Unreadable files are listed in the dashboard with the reason.

Word files are opened without Word, so macros never run. The reader skips deleted tracked changes, hidden text, and text that is tiny or the same colour as its background. Sometimes the background cannot be worked out, for example white text in a coloured shape. That text is kept and flagged for a person to check, because dropping it could hurt an honest candidate.

## 2. Hiring team input

The job description becomes a checklist that the team can edit before ranking. Each requirement has an importance: must have (3), important (2) or nice to have (1). Filters for experience, education and keywords are optional, and everyone they remove appears under **Left out** with the reason.

The app also warns about wording in the job description that may put groups off or that asks for age, gender or origin.

## 3. Ranking

**Stage 1, search.** BM25 finds exact words and embeddings find similar meaning. Reciprocal rank fusion combines the two orders and keeps the best 120 resumes.

**Stage 2, evidence.** `ms-marco-MiniLM-L6-v2` reads each requirement next to its three closest passages. A requirement gets the highest of these scores:

| Evidence | Score |
|---|---|
| Exact mention, used at work | 1.0 |
| Exact mention, only listed | 0.8 |
| Credential still in progress | 0.5 |
| Similar meaning | up to 0.95 |
| Shared key terms | up to 0.6 |

The result is shown as Strong (0.65 or more), Partial (0.35), Weak (0.15) or Not found.

**Final score.** Default weights are requirements 65, similar roles 20, minimum experience 10 and minimum education 5. The last two count only when a minimum is set. Meeting a minimum earns full marks and exceeding it adds nothing. Unknown values score as neutral and are flagged.

## Design decisions

**Why not let a language model rank the resumes?** Its order can change between runs and is hard to explain to a candidate. Here the retrieval half of RAG does the ranking, and generation is limited to an optional summary of evidence that was already quoted. The same input gives the same order.

**Why two search methods?** Keywords miss "built data pipelines" when the job says "ETL". Embeddings can miss exact names such as a certification. Using both covers each one's gaps.

**Why SQLite and not a vector database?** A few thousand resumes fit in memory, so a separate server would add work without a benefit. At a much larger scale, replace the storage in `ranker/store.py` and the search stage in `ranker/search.py`.

## Fairness

- Blinding happens before scoring, and ties are broken by a file fingerprint.
- Employment gaps, graduation years, extra years and school prestige are not used.
- The **Fairness check** view rescores the shortlist under seven identities and reports any change.

This does not prove the tool is fair. It should support a human decision, not replace one. The README lists what to check before real use.

## Measured results

Measured on 2,484 sample resumes, of which 2,481 were ranked (one had no readable text and two were duplicates).

| Check | Result |
|---|---|
| Top results from the expected job category, 8 job descriptions | Ranker 84%, keywords only 88%, embeddings only 77%, chance 5% |
| Score change across seven identities, 20 resumes | 0 with blinding. Without it, 5 of 20 moved, by up to 2 points |
| Link between score and resume length | 0.09 correlation |
| Time per ranking on a GPU | 4 to 5 seconds, after a first run of 25 to 35 seconds |

The category labels are rough, because relevant people are often filed under another category. Keywords alone score slightly higher on them. These numbers are a sanity check and do not show how well the tool predicts good hires. For that, have recruiters label a sample of your own resumes.

## Limits

- Word 95 and older files, RTF and OpenDocument files are not read. They are listed with a request to save them as .docx or PDF, or skipped if the extension is not .pdf, .docx or .doc.
- The parsing rules and models are built for English resumes.
- Blinding cannot catch every clue to identity.
- The dashboard has no login and listens on this computer only. Add sign-in, access control and a retention policy before sharing it across a team.
