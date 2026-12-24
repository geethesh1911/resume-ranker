"""Remove identity signals from the copy of the text that is used for scoring.

Published audits found that embedding models rank otherwise identical resumes differently by the
name on them, so the scoring models only receive blinded text. People, keyword filters and written
summaries always get the original. Every pattern has bounded
repetition, so a strange file cannot make a regex hang.
"""

from __future__ import annotations

import re

ANY_CASE = re.IGNORECASE

LANGUAGES = (
    "english spanish french german italian portuguese russian polish ukrainian greek turkish arabic hebrew "
    "persian farsi urdu hindi bengali punjabi gujarati marathi tamil telugu kannada malayalam mandarin "
    "cantonese chinese japanese korean vietnamese thai tagalog filipino indonesian malay swahili dutch "
    "swedish norwegian danish finnish czech hungarian romanian serbian croatian albanian armenian "
    "creole haitian somali amharic nepali sinhala"
).split()
_LANG = "(?:" + "|".join(LANGUAGES) + ")"

_GROUP = (
    r"(?:women'?s?|woman|men'?s|black|african(?:[- ]american)?|hispanic|latin[oaxe]s?|chican[oa]|asian|"
    r"south asian|chinese|indian|korean|pakistani|mexican|arab|native american|indigenous|christian|catholic|"
    r"baptist|methodist|lutheran|muslim|islamic|jewish|hindu|sikh|buddhist|lgbtq?\+?|lgbt|gay|lesbian|"
    r"transgender|queer|disabled|blind|deaf)"
)
_ORG = (
    r"(?:associations?|society|network|clubs?|students?|engineers|chamber|fraternity|sorority|church|temple|"
    r"mosque|synagogue|organi[sz]ation|caucus|league|alliance|union|fellowship|fund|scholarship|ministry|"
    r"professionals|lawyers|accountants|mbas|coders|bar)"
)

# Order matters: labelled fields go before the bare words inside them.
_PATTERNS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"[\w.+-]{1,64}\s?@\s?[\w-]{1,63}(?:\.[\w-]{1,20}){1,3}"), " "),
    (
        re.compile(
            r"(?:https?://|www\.)\S{1,200}|\b(?:linkedin|github|facebook|twitter|instagram)\.com\S{0,120}", ANY_CASE
        ),
        " ",
    ),
    (re.compile(r"(?<![\d/])\+?\d{0,3}[ .-]?\(?\d{3,5}\)?[ .-]?\d{3,5}[ .-]\d{3,5}(?![\d/])"), " "),
    (
        re.compile(
            r"\b\d{1,5} [\w .]{2,40}\b(?:street|st|avenue|ave|road|rd|lane|ln|drive|dr|boulevard|blvd|court|ct)\b\.?",
            ANY_CASE,
        ),
        " ",
    ),
    (re.compile(r"\b[A-Z]{2},? \d{5}(?:-\d{4})?\b"), " "),
    (
        re.compile(
            r"\b(?:date of birth|marital status|nationality|religion|name of (?:father|mother|spouse|husband))\b[^\n]{0,60}|"
            r"\b(?:birth ?date|d\.?o\.?b\.?|age|gender|sex|citizenship|"
            r"caste|race|ethnicity|(?:father|mother|husband|spouse)'?s? name|place of birth|blood group|"
            r"preferred pronouns|pronouns)\s{0,3}[:=-][^\n]{0,60}",
            ANY_CASE,
        ),
        " ",
    ),
    (re.compile(r"\b\d{2} years old\b|\baged? \d{2}\b", ANY_CASE), " "),
    (re.compile(r"\b(?:she/her(?:/hers)?|he/him(?:/his)?|they/them(?:/theirs)?)\b", ANY_CASE), " "),
    (re.compile(r"\b(?:Mr|Mrs|Ms|Miss|Mx|Shri|Smt)\.? (?=[A-Z][a-z])"), " "),
    (re.compile(r"\b(?:married|divorced|widowed|unmarried)\b", ANY_CASE), " "),
    (
        re.compile(
            r"\b(?:proud |devoted |working |single |stay[- ]at[- ]home )?(?:mother|father|mom|dad|parent) (?:of|to) "
            r"(?:\w{1,12} )?\w{1,12}\b",
            ANY_CASE,
        ),
        " ",
    ),
    (re.compile(r"\b(?:maternity|paternity|parental) leave\b", ANY_CASE), "leave"),
    (
        re.compile(
            rf"\b(?:national |international )?(?:society|association|union|league|network|alliance|chamber) (?:of|for) "
            rf"{_GROUP}\b(?: \w{{1,20}}){{0,2}}",
            ANY_CASE,
        ),
        "professional organization",
    ),
    (
        re.compile(
            rf"\b(?:national |international )?{_GROUP}(?: (?:in|and|&|\w{{1,20}})){{0,3}}? {_ORG}(?: {_ORG}){{0,2}}(?: of \w{{1,20}})?\b",
            ANY_CASE,
        ),
        "professional organization",
    ),
    (
        re.compile(
            r"\b(?:women|men|girls|boys|ladies)'?s? (?=(?:\w{1,12} )?(?:team|soccer|basketball|football|volleyball|softball|baseball|"
            r"lacrosse|tennis|golf|swim\w*|track|rugby|hockey|rowing|crew|cross country|gymnastics|wrestling|varsity|choir|glee)\b)",
            ANY_CASE,
        ),
        "",
    ),
    (re.compile(r"\b(?:himself|herself|she|he)\b", ANY_CASE), "they"),
    (re.compile(r"\b(?:his|her|hers|him)\b", ANY_CASE), "their"),
    (re.compile(r"\b(?:fe)?males?\b", ANY_CASE), "person"),
    # School names signal race, wealth and nationality. Degree and field of study are kept.
    (
        re.compile(
            r"\b(?:University|College|Institute|School) of (?:the )?[A-Z][\w.&'-]{1,25}"
            r"(?:(?:,| at| -)? [A-Z][\w.&'-]{1,25}){0,3}"
        ),
        "[school]",
    ),
    (
        re.compile(
            r"\b[\w-]{0,30}(?:[Uu]niversit(?:\u00e4t|\u00e9|\u00e0|eit|et|at)|Universidad\w{0,2}|Universidade|Hochschule)\b(?: [\w.-]{1,20}){0,3}"
        ),
        "[school]",
    ),
    (
        re.compile(
            r"\b(?:[A-Z][\w.&'-]{0,25} ){1,5}(?:State )?"
            r"(?:University|College|Institute|Polytechnic|Academy|High School|UNIVERSITY|COLLEGE|HIGH SCHOOL)\b"
            r"(?: of [A-Z][\w&'-]{1,25}(?: [A-Z][\w&'-]{1,25}){0,2})?"
        ),
        "[school]",
    ),
]

_SPOKEN = re.compile(
    rf"\b(?:fluent|native|bilingual|trilingual|multilingual|conversational|speaks?|spoken|proficien\w{{1,3}}|written)\b"
    rf"[^\n.;]{{0,40}}?\b{_LANG}\b(?:(?:,| and| &|/|, and) ?{_LANG}\b){{0,5}}"
    rf"|\b{_LANG}\b(?:(?:,| and| &|/|, and) ?{_LANG}\b){{0,5}}[^\n.;]{{0,12}}?\b(?:fluent|native|bilingual|speaker|speaking|conversational)\b",
    ANY_CASE,
)

_MONTH = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]{0,6}\.?,?"
_DATE = re.compile(
    rf"\b{_MONTH} ?(?:'\d{{2}}|\d{{4}})\b|\b\d{{1,2}} ?/ ?(?:\d{{1,2}} ?/ ?)?(?:19|20)\d{{2}}\b", ANY_CASE
)
_POINT = rf"(?:\d{{1,2}}\.(?:19|20)\d{{2}}|(?:19|20)\d{{2}}[-/.](?:0[1-9]|1[0-2])(?!\d)|{_MONTH} ?(?:'\d{{2}}|\d{{4}})|\d{{1,2}} ?/ ?(?:19|20)\d{{2}}|(?:19|20)\d{{2}})"
_RANGE = re.compile(
    rf"\b{_POINT}\s{{0,4}}(?:-|to|until|till|through)\s{{0,4}}(?:{_POINT}|present|current|now|today|till date)\b",
    ANY_CASE,
)
_ANY_YEAR = re.compile(r"\b(?:19|20)\d{2}\b")


def spoken_languages(text: str) -> str:
    """Language skills are set aside and used only when the job asks for a language."""
    return ". ".join(m.group(0) for m in _SPOKEN.finditer(text))


# First names that are also everyday or job words stay, because removing them would delete real content.
_WORDS_TOO = set(
    "grant mark will chase may june april august art bill rich frank drew rob sue faith grace hope joy summer dean major guy "
    "miles page case dale glen ray jay clay cliff rose lily ivy crystal amber ruby pearl victor earnest max penny olive "
    "sage forest reed stone chance chip skip van don gene sandy sunny angel christian israel".split()
)


def blind(text: str, section: str = "", name: list[str] | None = None) -> str:
    for full in name or []:
        text = re.sub(rf"\b{re.escape(full)}\b(?:'s)?", " ", text, flags=ANY_CASE)
        first = full.split()[0].capitalize()
        if len(first) >= 3 and first.lower() not in _WORDS_TOO:
            text = re.sub(rf"\b{re.escape(first)}\b(?:'s)?", " ", text)
    text = _SPOKEN.sub(" ", text)
    for pattern, replacement in _PATTERNS:
        text = pattern.sub(replacement, text)
    # Dates have already been turned into total experience. Left in, they reveal age.
    text = _DATE.sub(" ", _RANGE.sub(" ", text))
    if section in ("education", "certifications", "awards"):
        text = _ANY_YEAR.sub(" ", text)
    text = re.sub(r"\bCompany Name\b|\bCity ?, ?State\b", " ", text)  # placeholders in the sample data
    text = re.sub(r" ?(?:- ?){2,}| ,(?= |,|$)|\( ?\)", " ", text)
    text = re.sub(r"[^\S\n]+", " ", text)
    return re.sub(r"\n[\s,.;:|-]*(?=\n|$)", "", text).strip(" ,;|\n")
