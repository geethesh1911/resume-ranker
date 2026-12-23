"""Job description text -> a checklist the hiring manager can edit before ranking."""
from __future__ import annotations

import re

from .extract import clean_text

I = re.IGNORECASE
MUST, IMPORTANT, NICE = "Must have", "Important", "Nice to have"
WEIGHTS = {MUST: 3.0, IMPORTANT: 2.0, NICE: 1.0}
MAX_REQUIREMENTS = 25

_SECTIONS = [
    (NICE, r"nice[- ]to[- ]haves?|preferred(?: \w+){0,2}|bonus(?: \w+)?|desir(?:ed|able)(?: \w+){0,2}|good to have|pluses"),
    (MUST, r"(?:minimum |basic |key |job |required |essential |technical )?(?:requirements?|qualifications?|skills?)"
           r"(?: (?:and|&) (?:\w+ ?){1,3})?|must[- ]haves?|required(?: \w+){0,2}|what you(?:'ll)? (?:need|bring)|"
           r"who you are|what we(?:'re| are) looking for|about you|you have"),
    (IMPORTANT, r"(?:key |job |main |core |essential )?(?:responsibilities|duties|functions)(?: (?:and|&) \w+)?|"
                r"what you(?:'ll| will) (?:do|be doing)|the role|your role|day[- ]to[- ]day"),
    ("skip", r"benefits?|perks?|compensation|salary|about (?:us|the company|the team)|who we are|what we offer|why (?:join )?us|"
             r"why work .{0,30}|equal opportunity.{0,60}|how to apply|location|our (?:mission|values|culture)|company overview|"
             r"working conditions|physical (?:requirements|demands)|schedule|job type"),
    ("intro", r"(?:job |position |role )?(?:summary|description|overview|purpose)|about the (?:role|job|position)"),
]
_SECTIONS = [(k, re.compile(rf"^(?:{p})$", I)) for k, p in _SECTIONS]

_BOILERPLATE = re.compile(
    r"equal opportunit|regardless of|without regard|reasonable accommodat|401\(?k|health insurance|paid time off|\bpto\b|"
    r"salary|per (?:hour|annum)|\$\d|₹|background check|drug (?:test|screen)|authori[sz]ed to work|visa|sponsorship|"
    r"apply (?:now|today|online)|years of age|send your (?:cv|resume)|competitive (?:pay|package)", I)
_SOFT = re.compile(
    r"communication|team[- ]?(?:player|work)|interpersonal|self[- ](?:motivated|starter)|detail[- ]oriented|attention to detail|"
    r"fast[- ]paced|multi[- ]?task|work independently|positive attitude|organi[sz]ational skills|time management|passion|"
    r"problem[- ]solving", I)
_LEVELS = [(5, r"\bph\.? ?d\b|\bdoctorate\b"), (4, r"\bmaster'?s?\b(?! (?:data|schedul|plan|budget|service))|\bm\.?b\.?a\b|\bjuris doctor\b|\bJ\.?D\b"),
           (3, r"\b(?!high school|ged)\w+ degree\b(?! of)|\bbachelor'?s?\b|\bundergraduate degree\b|\bcollege degree\b|\bb\.? ?tech\b|\bb\.?s\.?c?\b(?= (?:in|degree))|\bdegree in\b"),
           (2, r"\bassociate'?s? degree\b|\bdiploma\b(?! or)"), (1, r"\bhigh school\b|\bged\b")]
_NUM = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split())}
_YEARS = re.compile(r"\b(\d{1,2}|" + "|".join(_NUM) + r")\b ?(?:\(\d{1,2}\) ?)?\+?(?: ?(?:-|to) ?\d{1,2})? ?\+? ?(?:or more )?(?:years?|yrs?)\b", I)

_EXCLUSIONARY = [
    (r"\b(?:young|youthful|recent (?:college )?graduates?|digital natives?|fresh graduates? only|below \d{2} years|under \d{2} years|"
     r"age (?:limit|between|below|under)[^.\n]{0,20})\b", "suggests an age preference"),
    (r"\b(?:rock ?stars?|ninjas?|gurus?|dominant|aggressive|manpower|salesm[ae]n|chairman|foreman|waitress(?:es)?|"
     r"(?:male|female)s?(?: candidates?| only| preferred)?)\b", "is gendered or tends to put some applicants off"),
    (r"\bnative (?:english )?speakers?\b", "excludes by national origin. Ask for a fluency level instead"),
    (r"\b(?:able[- ]bodied|unmarried|single only|cultur(?:e|al) fit)\b", "is not a job requirement and can hide bias"),
    (r"\b(?:tier[- ]?(?:1|one)|top[- ]tier|ivy league|elite|premier) (?:college|universit|school|institute)\w*",
     "filters by school prestige, not ability"),
]

_LEAD = re.compile(
    r"^(?:(?:strong|proven|solid|demonstrated|excellent|good|working|in-depth|deep|extensive|hands[- ]on|prior|previous|advanced|"
    r"relevant|professional|practical|basic|thorough|significant|minimum|at least|must have|must be|should have|have|has|having|you have|"
    r"required|ability to|able to|the|a|an|and|of|in|with|is|are|preferred|experience|experienced|expertise|knowledge|proficiency|proficient|familiarity|"
    r"familiar|you will|you'll|responsible for|understanding|skills?|skilled|track record|background|as|using)\b[ ,:]*)+", I)
_LIST = re.compile(r"\b(?:with|in|of|including|using|skills|tools|technologies)\b:? ([^.;()]{3,200})$|^[\w &/-]{3,30}: ([^.;]{3,200})$", I)


_SKILL_CUE = re.compile(r"\b(?:experience|knowledge|proficien\w+|familiar\w*|expertise|skill\w*|understanding|background)\b"
                        r"|^[\w &/-]{3,30}:|^(?:[\w.+#/-]+(?: [\w.+#/-]+)?, ){2,}", I)


def exclusionary_terms(text: str) -> list[str]:
    seen, out = set(), []
    for pattern, why in _EXCLUSIONARY:
        for m in re.finditer(pattern, text, I):
            if m.group(0).lower() not in seen:
                seen.add(m.group(0).lower())
                out.append(f'"{m.group(0).strip()}" {why}.')
    return out


def _split_list(text: str) -> list[str]:
    """'Experience with Python, SQL and Tableau' -> three requirements. 'Python or R' stays as one."""
    if re.search(r"\b(?:such as|e\.g|like|or)\b", text, I):
        return [text]                # alternatives: any one of them satisfies the requirement
    if not _SKILL_CUE.search(text):
        return [text]                # "Inspect, troubleshoot and repair aircraft" is one duty, not three
    m = _LIST.search(text)
    tail = (m[1] or m[2]) if m else text
    if "," not in tail and not (m and re.search(r" and | & ", tail) and len(tail.split()) <= 4):
        return [text]
    items = [re.sub(r"^(?:and|&) ", "", i.strip()) for i in re.split(r",| and (?=[^,]*$)", tail)]
    items = [i for i in items if i]
    return items if len(items) >= 2 and all(len(i.split()) <= 3 for i in items) else [text]


def _tidy(text: str) -> str:
    text = _YEARS.sub(" ", text)
    text = re.sub(r"\((?:required|preferred|must|optional|a plus)\)|\b(?:is|are|would be|will be)? ?(?:strongly |highly )?"
                  r"(?:preferred|required|desired|a (?:big |huge )?plus|a bonus|an advantage|nice to have|a must|essential|mandatory|desirable)\b",
                  " ", text, flags=I)
    text = re.sub(r"\s+", " ", text).strip(" .,;:-+")
    short = _LEAD.sub("", text).strip(" .,;:-+")
    return short if len(short) >= 2 else ""


def parse_jd(raw: str) -> dict:
    text = clean_text(raw or "")
    out = {"title": "", "requirements": [], "min_years": 0, "min_education": 0, "warnings": [], "text": text}
    if not text:
        return out
    out["warnings"] = exclusionary_terms(text)
    lines = []
    for line in text.split("\n"):
        line = re.sub(r"^(?:[-*•>]|\d{1,2}[.)]) ?", "", line).strip()
        if len(line.split()) > 30:        # prose: judge it sentence by sentence
            lines += [(s, False) for s in re.split(r"(?<=[.!?;]) ", line)]
        elif line:
            lines.append((line, True))

    m = re.search(r"^(?:job title|title|position|role) ?[:-] ?(.{2,80})$", text, I | re.M)
    kinds = lambda s: next((k for k, p in _SECTIONS if p.match(s.strip(" :*#-").replace("\u2019", "'"))), None)
    if m:
        out["title"] = m[1].strip()
    elif lines and len(lines[0][0].split()) <= 10 and not kinds(lines[0][0]):
        out["title"] = re.split(r" (?:for|to|at|who|with) (?=a |an |our |the |[A-Z])", lines[0][0])[0].strip(" .:")
    else:
        m = re.search(r"\b(?:looking for|seeking|hiring|need) (?:an? )?((?:[\w/+#-]+ ){0,4}[\w/+#-]+?)(?= (?:to|with|who|for|in|that)\b|[.,]|$)", text, I | re.M)
        out["title"] = m[1].strip() if m else ""

    section, seen = "intro", set()
    for line, structured in lines:
        inline = re.match(r"^([\w '&-]{4,40}): ?(.+)$", line)
        kind = kinds(line)
        if kind:
            section = kind
            continue
        if inline and kinds(inline[1]):
            section, line = kinds(inline[1]), inline[2]
        if section == "skip" or _BOILERPLATE.search(line) or (line, structured) == lines[0] and line.startswith(out["title"] or "\0") and not _YEARS.search(line) or re.match(r"(?:job )?(?:title|position) ?[:-]", line, I):
            continue

        level = section if section in WEIGHTS else IMPORTANT
        if re.search(r"\b(?:preferred|nice to have|a plus|bonus|desir(?:ed|able)|advantage|ideally|optional)\b", line, I):
            level = NICE
        elif re.search(r"\b(?:must|required|mandatory|essential)\b", line, I):
            level = MUST

        years = [int(y) if y.isdigit() else _NUM[y.lower()] for y in _YEARS.findall(line)]
        if years and level != NICE and re.search(r"experience|background|work|industry|role|year", line, I):
            out["min_years"] = max(out["min_years"], min(max(years), 20))
        found = [lv for lv, p in _LEVELS if re.search(p, line, I)]
        if re.search(r"\bassociate'?s? degree\b|\b(?:master'?s?|doctora\w+) degree\b", line, I) and not re.search(r"bachelor", line, I):
            found = [lv for lv in found if lv != 3]
        if found:
            if level != NICE:
                out["min_education"] = max(out["min_education"], min(found))
            field = re.search(r"\b(?:degree|bachelor'?s?|master'?s?|diploma)(?: degree)? (?:in|of) ([^.;()]{3,80})", line, I)
            field = re.sub(r"\b(?:or|and) (?:an? )?(?:related|similar|equivalent|other relevant).*|, *$", "", field[1], flags=I).strip(" ,") if field else ""
            before = re.search(r"\b([A-Za-z]+) degree\b", line)
            if not field and before and not re.match(r"(?:a|an|the|bachelor|master|college|associate|undergraduate|graduate|university|advanced|relevant|related|year|s)$", before[1], I):
                field = before[1]
            line = f"Degree in {field}" if field else ""
        elif section == "intro" and not (structured and len(lines) > 3) and not re.search(
                r"you(?:'ll| will)|experience|skill|knowledge|proficien|must|required|responsib|ability|certif|familiar|expert|licen[sc]e", line, I):
            continue
        elif section == "intro" and re.match(r"(?:we|our|the company|join)\b", line, I) and not years and not re.search(r"experience|skill|knowledge", line, I):
            continue
        elif section == "intro" and structured and len(line.split()) > 14 and not years:
            continue
        for item in _split_list(line.strip(" .;")):
            item = _tidy(item)
            key = re.sub(r"\W+", " ", item.lower()).strip()
            if len(key) < 1 or key in seen or exclusionary_terms(item) or len(item) > 300:
                continue
            seen.add(key)
            soft = _SOFT.search(item) and len(item.split()) <= 14
            out["requirements"].append({"requirement": item, "importance": NICE if soft else level})
    order = {MUST: 0, IMPORTANT: 1, NICE: 2}
    if len(out["requirements"]) > MAX_REQUIREMENTS:
        out["warnings"].append(f"The JD lists {len(out['requirements'])} requirements. The {MAX_REQUIREMENTS} most important were kept.")
        out["requirements"] = sorted(out["requirements"], key=lambda r: order[r["importance"]])[:MAX_REQUIREMENTS]
    return out
