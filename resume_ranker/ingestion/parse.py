"""Clean resume text -> sections, total experience, education level and passages."""

from __future__ import annotations

import hashlib
import re
from datetime import date

from .redact import LANGUAGES, blind, spoken_languages

ANY_CASE = re.IGNORECASE

_HEADINGS = {
    "summary": "summary|professional summary|executive summary|career overview|executive profile|profile|"
    "professional profile|career focus|objective|career objective|professional overview|about me|overview|"
    "summary of qualifications|professional objective|personal statement",
    "skills": "skills|technical skills|key skills|core competencies|competencies|highlights|core qualifications|"
    "qualifications|skill highlights|core strengths|strengths|areas of expertise|expertise|computer skills|"
    "summary of skills|additional skills|technical skills and qualifications|tools|technologies|"
    "skills & tools|skills and tools|technical proficiencies|technical expertise|it skills|professional skills|"
    "key competencies|skill set|skillset",
    "experience": "experience|work experience|professional experience|work history|employment history|employment|"
    "relevant experience|career history|professional background|military experience|internships|"
    "internship|volunteer experience|teaching experience|additional experience|employment details|"
    "professional history|career summary|work summary|industry experience|organizational experience",
    "education": "education|education and training|educational background|academic background|education and coursework|"
    "academic qualifications|academic qualification|educational qualifications|educational qualification|"
    "educational details|academic details|academic profile|scholastics|education & training|academics|qualifications and education",
    "certifications": "certifications|licenses|certificates|credentials|licenses and certifications|"
    "certifications and licenses|professional development|training|courses|certification",
    "projects": "project details|project experience|projects handled|projects|portfolio|publications|presentations|key projects|academic projects|personal projects|research",
    "awards": "accomplishments|core accomplishments|career accomplishments|achievements|awards|honors|"
    "awards and honors|activities and honors|honors and awards|key achievements|additional information",
    "languages": "languages|language skills|languages known",
    # Not scored: these say who someone is, not whether they can do the job.
    "excluded": "personal information|personal details|personal data|interests|hobbies|hobbies and interests|"
    "interests and hobbies|affiliations|professional affiliations|memberships|references|activities|"
    "community service|community involvement|declaration|personal|extracurricular activities",
}
HEADINGS = {h: canon for canon, names in _HEADINGS.items() for h in names.split("|")}

TITLE_WORDS = set(
    "accountant administrator advisor advocate agent analyst architect artist assistant associate attendant attorney "
    "auditor baker banker bookkeeper buyer captain cashier chef clerk coach consultant controller cook coordinator "
    "counselor designer developer director driver editor educator engineer estimator executive foreman generalist "
    "instructor intern inspector lawyer lead leader librarian machinist manager marketer mechanic nurse officer "
    "operator paralegal pilot planner president principal producer professional programmer recruiter representative "
    "researcher scientist secretary server specialist stylist superintendent supervisor teacher technician teller "
    "therapist trainer tutor vp writer accounting finance sales marketing engineering technology information human "
    "resources business development operations construction healthcare fitness banking digital media public relations "
    "aviation agriculture apparel resume curriculum vitae cv".split()
)

_M = "jan feb mar apr may jun jul aug sep oct nov dec".split()
_MON = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]{0,6}\.?,?"
_POINT = rf"(?:{_MON} ?(?:'\d{{2}}|\d{{4}})|\d{{1,2}} ?/ ?\d{{4}}|(?<!\d)\d{{1,2}}\.(?:19|20)\d{{2}}|(?:19|20)\d{{2}}[-/.](?:0[1-9]|1[0-2])(?!\d)|(?<![\d/])(?:19|20)\d{{2}}(?![\d/]))"
_NOW = r"(?:present|current(?:ly)?|now|today|till date|date|ongoing)"
_RANGE = re.compile(rf"({_POINT})\s{{0,4}}(?:to|-|until|till|through)\s{{0,4}}({_POINT}|{_NOW}\b)", ANY_CASE)
_STATED = re.compile(
    r"\b(\d{1,2}) ?\+? ?(?:plus )?(?:years?|yrs?)\b(?=[^.\n]{0,60}\b(?:experience|expertise|background|career)\b)"
    r"|\bexperience[^.\n]{0,30}?\b(\d{1,2}) ?\+? ?(?:years?|yrs?)\b",
    ANY_CASE,
)

EDU_LABELS = {
    0: "Not stated",
    1: "High school",
    2: "Associate / diploma",
    3: "Bachelor's",
    4: "Master's",
    5: "Doctorate",
}
_EDU_ANY = [  # unambiguous wording, accepted anywhere in the document
    (5, r"\bph\.? ?d\b|\bdoctorate\b|\bdoctor of\b"),
    (4, r"\bmaster'?s? (?:of|in|degree)\b|\bmaster's\b|\bm\.?b\.?a\b|\bm\.? ?tech\b|\bjuris doctor\b|\bpgdm\b"),
    (3, r"\bbachelor'?s?\b|\bb\.? ?tech\b|\bb\.? ?com\b|\bundergraduate degree\b|\bbaccalaureate\b"),
    (2, r"\bassociate'?s? (?:degree|of|in)\b"),
]
_EDU_SECTION = [  # short forms that mean something else outside an education section (MS Word, MA the state)
    (5, r"\bJ\.?D\.?\b|\bM\.?D\.?\b|\bEd\.?D\.?\b|\bD\.?B\.?A\.?\b"),
    (
        4,
        r"\bM\.?S\.?c?\.?\b(?! ?(?:Word|Office|Excel|Access))|\bM\.?A\.?\b(?!,? ?\d{5})|\bM\.?Ed\b|\bMCA\b|\bM\.?Com\b|\b[Mm]asters?\b",
    ),
    (3, r"\bB\.?S\.?c?\.?\b|\bB\.?A\.?\b|\bB\.?E\.?\b|\bBBA\b|\bBCA\b|\bB\.?F\.?A\.?\b|\bB\.?Ed\b"),
    (2, r"\bA\.?A\.?S?\.?\b|\bA\.?S\.?\b|\b[Dd]iploma\b|\b[Aa]ssociates?\b"),
    (1, r"(?i:\bhigh school\b|\bGED\b|\bsecondary school\b|\b12th\b|\bHSC\b|\bCBSE\b|\bhigher secondary\b)"),
]
_UNFINISHED = re.compile(
    r"pursuing|in progress|expected|candidate for|currently enrolled|coursework (?:toward|completed)|"
    r"did not (?:complete|graduate)|incomplete|credits? (?:toward|completed)|anticipated",
    ANY_CASE,
)


def heading_of(line: str) -> str | None:
    key = re.sub(r"\s+", " ", re.sub(r"[^a-z& ]", " ", line.lower())).strip()
    if not key or len(key) > 45:
        return None
    if key in HEADINGS:
        return HEADINGS[key]
    if line.isupper() and len(key.split()) <= 5:
        for word, canon in (("experience", "experience"), ("education", "education"), ("skills", "skills")):
            if word in key.split():
                return canon
    return None


def split_sections(text: str) -> list[tuple[str, str]]:
    sections, current, lines = [], "header", []
    for line in text.split("\n"):
        inline = re.match(r"^([A-Za-z &]{4,40}):\s*(\S.*)$", line)  # "Skills: Python, SQL"
        canon = heading_of(line) or (heading_of(inline[1]) if inline else None)
        if canon:
            sections.append((current, "\n".join(lines)))
            current, lines = canon, ([inline[2]] if inline and not heading_of(line) else [])
        else:
            lines.append(line)
    sections.append((current, "\n".join(lines)))
    return [(s, t.strip()) for s, t in sections if t.strip()]


def split_header(header: str) -> tuple[list[str], str]:
    """Leading short lines are name and contact details. Returns (names to ignore in scoring, the rest)."""
    lines, names, i = header.split("\n"), [], 0
    for i, line in enumerate(lines):
        if len(line.split()) >= 8 or i >= 10:
            break
        candidate = re.sub(r"^name ?[:-] ?|\b(?:mr|mrs|ms|dr)\.? ", "", line, flags=ANY_CASE)
        candidate = re.split(r"[,|(]| - ", candidate)[0].strip()
        words = candidate.split()
        if (
            not names
            and 2 <= len(words) <= 4
            and all(re.fullmatch(r"[^\W\d_][\w.'-]*", w) for w in words)
            and not TITLE_WORDS & {w.lower().rstrip("s.") for w in words}
        ):
            names.append(candidate)
    else:
        i = len(lines)
    return names, "\n".join(lines[i:])


def _month(token: str, as_of: int) -> int | None:
    token = token.lower().strip(" .,")
    token = re.sub(r"^(\d{4})[-/.](\d{2})$", r"\2/\1", token).replace(".", "/" if token[:1].isdigit() else "")
    if re.fullmatch(_NOW, token):
        return as_of
    year = re.search(r"(\d{4})$|'(\d{2})$", token)
    if not year:
        return None
    y = int(year[1]) if year[1] else (2000 if int(year[2]) < 50 else 1900) + int(year[2])
    if token[:3] in _M:
        m = _M.index(token[:3])
    elif "/" in token:
        m = int(token.split("/")[0]) - 1
        if not 0 <= m <= 11:
            return None
    else:
        m = 0
    return y * 12 + m


def experience_years(text: str, as_of: date) -> float:
    """Total time in work. Overlapping jobs are merged so they count once."""
    now, spans = as_of.year * 12 + as_of.month - 1, []
    for a, b in _RANGE.findall(text):
        start, end = _month(a, now), _month(b, now)
        if start is None or end is None or start < 1950 * 12 or start > now:
            continue
        if end == start:
            end += 6 if re.fullmatch(r"\d{4}", a.strip()) else 1
        if end > start:
            spans.append((start, min(end, now + 1)))
    total, last = 0, 0
    for start, end in sorted(spans):
        total += max(0, end - max(start, last))
        last = max(last, end)
    return round(total / 12, 1)


def education_level(text: str, education_text: str) -> tuple[int, bool]:
    """Highest completed level, and whether a higher one is still in progress."""
    best, unfinished = 0, 0
    for source, table, flags in ((text, _EDU_ANY, ANY_CASE), (education_text, _EDU_SECTION, 0)):
        for level, pattern in table:
            for m in re.finditer(pattern, source, flags):
                before = source[max(0, m.start() - 60) : m.start()].rsplit("\n", 1)[-1]
                after = source[m.end() : m.end() + 80].split("\n", 1)[0]
                context = before + m[0] + after
                if _UNFINISHED.search(context):
                    unfinished = max(unfinished, level)
                else:
                    best = max(best, level)
                    break
    return best, unfinished > best


def _sentences(line: str, size: int) -> list[str]:
    out = []
    for s in re.split(r"(?<=[.!?;]) (?=[A-Z\-])", line):
        words = s.split()
        out += [" ".join(words[i : i + size]) for i in range(0, len(words), size)]
    return out


def _units(text: str, section: str, names: list[str], size: int) -> list[tuple[str, str]]:
    """(text to score, original text) for every line or sentence. The first is '' when only identity details were there."""
    out = []
    for line in text.split("\n"):
        original, scored = _sentences(line, size), _sentences(blind(line, section, names), size)
        if not scored:
            out += [("", o) for o in original]
        elif len(scored) >= len(original):
            out += [(s, original[i * len(original) // len(scored)]) for i, s in enumerate(scored)]
        else:  # a sentence disappeared, so share the originals out in order
            groups = [[] for _ in scored]
            for j, o in enumerate(original):
                groups[j * len(scored) // len(original)].append(o)
            out += [(s, " ".join(g)) for s, g in zip(scored, groups)]
    return out


def _chunks(text: str, section: str = "", names: list[str] | None = None, size: int = 50) -> list[tuple[str, str]]:
    """Passages of about `size` words with one unit of overlap, as (text to score, original text).

    Lengths are counted on the scored text, so a longer name cannot move a passage boundary.
    """

    def close(units):
        shown = [o for i, (_, o) in enumerate(units) if i == 0 or o != units[i - 1][1]]
        return "\n".join(s for s, _ in units if s), "\n".join(shown)

    out, cur, n = [], [], 0
    for unit in _units(text, section, names or [], size):
        k = len(unit[0].split())
        if n and n + k > size:
            out.append(close(cur))
            last = next(u for u in reversed(cur) if u[0])
            cur = [last] if len(last[0].split()) < 12 else []
            n = sum(len(u[0].split()) for u in cur)
        cur.append(unit)
        n += k
    if cur:
        out.append(close(cur))
    return out


def looks_english(text: str) -> bool:
    words = re.findall(r"[^\W\d_]+", text.lower())[:1500]
    if len(words) < 40:
        return True
    common = {"the", "and", "of", "to", "in", "for", "with", "a", "on", "as", "at", "by", "from", "is"}
    return sum(w in common for w in words) / len(words) > 0.04


def parse_resume(ex: dict, today: date | None = None) -> dict:
    today, text = today or date.today(), ex["text"]
    flags = list(ex["flags"])
    sections = split_sections(text)
    names, rest = split_header(sections[0][1]) if sections and sections[0][0] == "header" else ([], "")
    if sections and sections[0][0] == "header":
        sections[0] = ("summary", rest)

    def by(*wanted):
        return "\n".join(body for section, body in sections if section in wanted)

    # The same phrase standing alone, or before a date, in the work history is a job title ("Key Holder"), not a name.
    names = [
        n
        for n in names
        if not re.search(rf"^\W*{re.escape(n)}\s*(?:$|[,|(\d-]|{_MON})", by("experience"), ANY_CASE | re.M)
    ]

    # "Present" means the day the resume was written, not today: an old file must not gain years.
    as_of = date.fromisoformat(ex["created"]) if ex.get("created") else today
    explicit = [int(y) for y in re.findall(r"\b(?:19|20)\d{2}\b", by("experience"))]
    if explicit and as_of.year < min(max(explicit), today.year):
        as_of = today

    dated = experience_years(by("experience") or by("summary", "projects", "awards", "skills"), as_of)
    stated = max([int(a or b) for a, b in _STATED.findall(text)] or [0])
    stated = stated if stated <= 50 else 0
    years = max(dated, stated) or None
    if stated and dated and stated - dated >= 3:
        flags.append(f"States {stated} years of experience, but the listed dates add up to {dated:g}")
    if years is None:
        flags.append("Years of experience could not be worked out")

    edu, in_progress = education_level(text, by("education", "certifications"))
    if in_progress:
        flags.append("A higher degree appears to be unfinished, so it was not counted")
    found = {s for s, _ in sections}
    if not found & {"experience", "education", "skills"}:
        flags.append("No standard resume sections found. It may be a different kind of document")
    if not looks_english(text):
        flags.append("May not be in English. Scores are unreliable, so review by hand")
    if re.search(
        r"\b(?:ignore|disregard) (?:all |any )?(?:the )?(?:previous|prior|above) (?:instructions|prompts?)\b"
        r"|\b(?:rank|score|rate) this (?:candidate|resume|applicant) (?:first|highest|top|as)\b",
        text,
        ANY_CASE,
    ):
        flags.append("Contains text aimed at manipulating AI screening")

    chunks = []
    for section, body in sections:
        if section == "excluded":
            continue
        if section == "languages":
            body = ", ".join(
                w
                for w in re.findall(r"[A-Za-z]+", body)
                if w.lower() in LANGUAGES + ["fluent", "native", "basic", "conversational", "bilingual"]
            )
            chunks += [("languages", body, body)] if body else []
            continue
        chunks += [
            (section, scored, original) for scored, original in _chunks(body, section, names) if len(scored) > 15
        ]
    spoken = spoken_languages(by("summary", "skills", "experience", "education"))
    if spoken:
        chunks.append(("languages", spoken, spoken))

    return {
        "years": years,
        "education": edu,
        "chunks": chunks,
        "flags": flags,
        "text_hash": hashlib.sha256(re.sub(r"\W+", "", text.lower()).encode()).hexdigest(),
    }
