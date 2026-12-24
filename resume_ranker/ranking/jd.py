"""Job description text -> a checklist the hiring manager can edit before ranking."""

from __future__ import annotations

import re

from ..ingestion.extract import clean_text

ANY_CASE = re.IGNORECASE
MUST, IMPORTANT, NICE = "Must have", "Important", "Nice to have"
WEIGHTS = {MUST: 3.0, IMPORTANT: 2.0, NICE: 1.0}
MAX_REQUIREMENTS = 25

_SECTIONS = [
    (
        NICE,
        r"nice[- ]to[- ]haves?|preferred(?: \w+){0,2}|bonus(?: \w+)?|desir(?:ed|able)(?: \w+){0,2}|good to have|pluses",
    ),
    (
        MUST,
        r"(?:minimum |basic |key |job |required |essential |technical )?(?:requirements?|qualifications?|skills?)"
        r"(?: (?:and|&) (?:\w+ ?){1,3})?|must[- ]haves?|required(?: \w+){0,2}|what you(?:'ll)? (?:need|bring)|"
        r"who you are|what we(?:'re| are) looking for|about you|you have",
    ),
    (
        IMPORTANT,
        r"(?:key |job |main |core |essential )?(?:responsibilities|duties|functions)(?: (?:and|&) \w+)?|"
        r"what you(?:'ll| will) (?:do|be doing)|the role|your role|day[- ]to[- ]day",
    ),
    (
        "skip",
        r"benefits?|perks?|compensation|salary|about (?:us|the company|the team)|who we are|what we offer|why (?:join )?us|"
        r"why work .{0,30}|equal opportunity.{0,60}|how to apply|location|our (?:mission|values|culture)|company overview|"
        r"working conditions|physical (?:requirements|demands)|schedule|job type",
    ),
    ("intro", r"(?:job |position |role )?(?:summary|description|overview|purpose)|about the (?:role|job|position)"),
]
_SECTIONS = [(k, re.compile(rf"^(?:{p})$", ANY_CASE)) for k, p in _SECTIONS]

_BOILERPLATE = re.compile(
    r"equal opportunit|regardless of|without regard|reasonable accommodat|401\(?k|health insurance|paid time off|\bpto\b|"
    r"salary|per (?:hour|annum)|\$\d|₹|background check|drug (?:test|screen)|authori[sz]ed to work|visa|sponsorship|"
    r"apply (?:now|today|online)|years of age|send your (?:cv|resume)|competitive (?:pay|package)",
    ANY_CASE,
)
_SOFT = re.compile(
    r"communication|team[- ]?(?:player|work)|interpersonal|self[- ](?:motivated|starter)|detail[- ]oriented|attention to detail|"
    r"fast[- ]paced|multi[- ]?task|work independently|positive attitude|organi[sz]ational skills|time management|passion|"
    r"problem[- ]solving",
    ANY_CASE,
)
_LEVELS = [
    (5, r"\bph\.? ?d\b|\bdoctorate\b"),
    (4, r"\bmaster'?s?\b(?! (?:data|schedul|plan|budget|service))|\bm\.?b\.?a\b|\bjuris doctor\b|\bJ\.?D\b"),
    (
        3,
        r"\b(?!high school|ged)\w+ degree\b(?! of)|\bbachelor'?s?\b|\bundergraduate degree\b|\bcollege degree\b|\bb\.? ?tech\b|\bb\.?s\.?c?\b(?= (?:in|degree))|\bdegree in\b",
    ),
    (2, r"\bassociate'?s? degree\b|\bdiploma\b(?! or)"),
    (1, r"\bhigh school\b|\bged\b"),
]
_NUM = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split())}
_YEARS = re.compile(
    r"\b(\d{1,2}|"
    + "|".join(_NUM)
    + r")\b ?(?:\(\d{1,2}\) ?)?\+?(?: ?(?:-|to) ?\d{1,2})? ?\+? ?(?:or more )?(?:years?|yrs?)\b",
    ANY_CASE,
)

_EXCLUSIONARY = [
    (
        r"\b(?:young|youthful|recent (?:college )?graduates?|digital natives?|fresh graduates? only|below \d{2} years|under \d{2} years|"
        r"age (?:limit|between|below|under)[^.\n]{0,20})\b",
        "suggests an age preference",
    ),
    (
        r"\b(?:rock ?stars?|ninjas?|gurus?|dominant|aggressive|manpower|salesm[ae]n|chairman|foreman|waitress(?:es)?|"
        r"(?:male|female)s?(?: candidates?| only| preferred)?)\b",
        "is gendered or tends to put some applicants off",
    ),
    (r"\bnative (?:english )?speakers?\b", "excludes by national origin. Ask for a fluency level instead"),
    (r"\b(?:able[- ]bodied|unmarried|single only|cultur(?:e|al) fit)\b", "is not a job requirement and can hide bias"),
    (
        r"\b(?:tier[- ]?(?:1|one)|top[- ]tier|ivy league|elite|premier) (?:college|universit|school|institute)\w*",
        "filters by school prestige, not ability",
    ),
]

_LEAD = re.compile(
    r"^(?:(?:strong|proven|solid|demonstrated|excellent|good|working|in-depth|deep|extensive|hands[- ]on|prior|previous|advanced|"
    r"relevant|professional|practical|basic|thorough|significant|minimum|at least|must have|must be|should have|have|has|having|you have|"
    r"required|ability to|able to|the|a|an|and|of|in|with|is|are|preferred|experience|experienced|expertise|knowledge|proficiency|proficient|familiarity|"
    r"familiar|you will|you'll|responsible for|understanding|skills?|skilled|track record|background|as|using)\b[ ,:]*)+",
    ANY_CASE,
)
_LIST = re.compile(
    r"\b(?:with|in|of|including|using|skills|tools|technologies)\b:? ([^.;()]{3,200})$|^[\w &/-]{3,30}: ([^.;]{3,200})$",
    ANY_CASE,
)


_SKILL_CUE = re.compile(
    r"\b(?:experience|knowledge|proficien\w+|familiar\w*|expertise|skill\w*|understanding|background)\b"
    r"|^[\w &/-]{3,30}:|^(?:[\w.+#/-]+(?: [\w.+#/-]+)?, ){2,}",
    ANY_CASE,
)


_LABELLED_TITLE = re.compile(r"^(?:job title|title|position|role) ?[:-] ?(.{2,80})$", ANY_CASE | re.M)
_TITLE_LINE = re.compile(r"(?:job )?(?:title|position) ?[:-]", ANY_CASE)
_TITLE_IN_PROSE = re.compile(
    r"\b(?:looking for|seeking|hiring|need) (?:an? )?((?:[\w/+#-]+ ){0,4}[\w/+#-]+?)"
    r"(?= (?:to|with|who|for|in|that)\b|[.,]|$)",
    ANY_CASE | re.M,
)
_OPTIONAL = re.compile(
    r"\b(?:preferred|nice to have|a plus|bonus|desir(?:ed|able)|advantage|ideally|optional)\b", ANY_CASE
)
_REQUIRED = re.compile(r"\b(?:must|required|mandatory|essential)\b", ANY_CASE)
_ABOUT_WORK = re.compile(r"experience|background|work|industry|role|year", ANY_CASE)
_ABOUT_CANDIDATE = re.compile(
    r"you(?:'ll| will)|experience|skill|knowledge|proficien|must|required|responsib|ability|certif|familiar|expert|"
    r"licen[sc]e",
    ANY_CASE,
)
_ABOUT_COMPANY = re.compile(r"(?:we|our|the company|join)\b", ANY_CASE)
_OTHER_DEGREE = re.compile(r"\bassociate'?s? degree\b|\b(?:master'?s?|doctora\w+) degree\b", ANY_CASE)
_FIELD_AFTER = re.compile(
    r"\b(?:degree|bachelor'?s?|master'?s?|diploma)(?: degree)? (?:in|of) ([^.;()]{3,80})", ANY_CASE
)
_RELATED = re.compile(r"\b(?:or|and) (?:an? )?(?:related|similar|equivalent|other relevant).*|, *$", ANY_CASE)
_NOT_A_FIELD = re.compile(
    r"(?:a|an|the|bachelor|master|college|associate|undergraduate|graduate|university|advanced|relevant|related|year|s)$",
    ANY_CASE,
)


def exclusionary_terms(text: str) -> list[str]:
    seen, out = set(), []
    for pattern, why in _EXCLUSIONARY:
        for m in re.finditer(pattern, text, ANY_CASE):
            if m.group(0).lower() not in seen:
                seen.add(m.group(0).lower())
                out.append(f'"{m.group(0).strip()}" {why}.')
    return out


def _split_list(text: str) -> list[str]:
    """'Experience with Python, SQL and Tableau' -> three requirements. 'Python or R' stays as one."""
    if re.search(r"\b(?:such as|e\.g|like|or)\b", text, ANY_CASE):
        return [text]  # alternatives: any one of them satisfies the requirement
    if not _SKILL_CUE.search(text):
        return [text]  # "Inspect, troubleshoot and repair aircraft" is one duty, not three
    m = _LIST.search(text)
    tail = (m[1] or m[2]) if m else text
    if "," not in tail and not (m and re.search(r" and | & ", tail) and len(tail.split()) <= 4):
        return [text]
    items = [re.sub(r"^(?:and|&) ", "", i.strip()) for i in re.split(r",| and (?=[^,]*$)", tail)]
    items = [i for i in items if i]
    return items if len(items) >= 2 and all(len(i.split()) <= 3 for i in items) else [text]


def _tidy(text: str) -> str:
    text = _YEARS.sub(" ", text)
    text = re.sub(
        r"\((?:required|preferred|must|optional|a plus)\)|\b(?:is|are|would be|will be)? ?(?:strongly |highly )?"
        r"(?:preferred|required|desired|a (?:big |huge )?plus|a bonus|an advantage|nice to have|a must|essential|mandatory|desirable)\b",
        " ",
        text,
        flags=ANY_CASE,
    )
    text = re.sub(r"\s+", " ", text).strip(" .,;:-+")
    short = _LEAD.sub("", text).strip(" .,;:-+")
    return short if len(short) >= 2 else ""


def _heading(line: str) -> str | None:
    line = line.strip(" :*#-").replace("\u2019", "'")
    return next((kind for kind, pattern in _SECTIONS if pattern.match(line)), None)


def _lines(text: str) -> list[tuple[str, bool]]:
    """(line, True) for normal lines. Long prose is split into sentences, marked False."""
    out = []
    for line in text.split("\n"):
        line = re.sub(r"^(?:[-*•>]|\d{1,2}[.)]) ?", "", line).strip()
        if len(line.split()) > 30:
            out += [(sentence, False) for sentence in re.split(r"(?<=[.!?;]) ", line)]
        elif line:
            out.append((line, True))
    return out


def _title(text: str, first_line: str) -> str:
    labelled = _LABELLED_TITLE.search(text)
    if labelled:
        return labelled[1].strip()
    if first_line and len(first_line.split()) <= 10 and not _heading(first_line):
        return re.split(r" (?:for|to|at|who|with) (?=a |an |our |the |[A-Z])", first_line)[0].strip(" .:")
    in_prose = _TITLE_IN_PROSE.search(text)
    return in_prose[1].strip() if in_prose else ""


def _importance(line: str, section: str) -> str:
    if _OPTIONAL.search(line):
        return NICE
    if _REQUIRED.search(line):
        return MUST
    return section if section in WEIGHTS else IMPORTANT


def _years(line: str) -> int:
    found = [int(y) if y.isdigit() else _NUM[y.lower()] for y in _YEARS.findall(line)]
    return min(max(found, default=0), 20)


def _education(line: str) -> int:
    """The lowest education level that satisfies the line, or 0 if it does not mention one."""
    levels = [level for level, pattern in _LEVELS if re.search(pattern, line, ANY_CASE)]
    if _OTHER_DEGREE.search(line) and not re.search(r"bachelor", line, ANY_CASE):
        levels = [level for level in levels if level != 3]
    return min(levels, default=0)


def _degree_requirement(line: str) -> str:
    """'Bachelor's degree in Accounting or related field' -> 'Degree in Accounting'."""
    after = _FIELD_AFTER.search(line)
    if after:
        field = _RELATED.sub("", after[1]).strip(" ,")
        if field:
            return f"Degree in {field}"
    before = re.search(r"\b([A-Za-z]+) degree\b", line)
    return f"Degree in {before[1]}" if before and not _NOT_A_FIELD.match(before[1]) else ""


def _is_filler(line: str, structured: bool, short_text: bool) -> bool:
    """Introduction text that says nothing about what the candidate needs."""
    if (short_text or not structured) and not _ABOUT_CANDIDATE.search(line):
        return True
    if _YEARS.search(line):
        return False
    about_company = _ABOUT_COMPANY.match(line) and not re.search(r"experience|skill|knowledge", line, ANY_CASE)
    return bool(about_company) or (structured and len(line.split()) > 14)


def parse_jd(raw: str) -> dict:
    text = clean_text(raw or "")
    out = {"title": "", "requirements": [], "min_years": 0, "min_education": 0, "warnings": [], "text": text}
    if not text:
        return out
    out["warnings"] = exclusionary_terms(text)
    lines = _lines(text)
    title = out["title"] = _title(text, lines[0][0] if lines else "")

    section, seen = "intro", set()
    for line, structured in lines:
        if _heading(line):
            section = _heading(line)
            continue
        labelled = re.match(r"^([\w '&-]{4,40}): ?(.+)$", line)  # "Requirements: Python, SQL"
        if labelled and _heading(labelled[1]):
            section, line = _heading(labelled[1]), labelled[2]
        is_title = (line, structured) == lines[0] and title and line.startswith(title) and not _YEARS.search(line)
        if section == "skip" or is_title or _BOILERPLATE.search(line) or _TITLE_LINE.match(line):
            continue

        importance = _importance(line, section)
        if importance != NICE and _ABOUT_WORK.search(line):
            out["min_years"] = max(out["min_years"], _years(line))
        education = _education(line)
        if education:
            if importance != NICE:
                out["min_education"] = max(out["min_education"], education)
            line = _degree_requirement(line)
        elif section == "intro" and _is_filler(line, structured, short_text=len(lines) <= 3):
            continue
        for item in map(_tidy, _split_list(line.strip(" .;"))):
            key = re.sub(r"\W+", " ", item.lower()).strip()
            if not key or key in seen or len(item) > 300 or exclusionary_terms(item):
                continue
            seen.add(key)
            soft = _SOFT.search(item) and len(item.split()) <= 14
            out["requirements"].append({"requirement": item, "importance": NICE if soft else importance})

    found = len(out["requirements"])
    if found > MAX_REQUIREMENTS:
        out["warnings"].append(f"The JD lists {found} requirements. The {MAX_REQUIREMENTS} most important were kept.")
        out["requirements"].sort(key=lambda r: -WEIGHTS[r["importance"]])
        del out["requirements"][MAX_REQUIREMENTS:]
    return out
