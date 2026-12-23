"""PDF bytes -> clean text plus warnings. Never raises on a bad file."""
from __future__ import annotations

import re
import unicodedata
from datetime import date

import numpy as np
import pymupdf

pymupdf.TOOLS.mupdf_display_errors(False)
pymupdf.TOOLS.mupdf_display_warnings(False)

MAX_BYTES = 20 * 1024 * 1024
MAX_PAGES = 15
MIN_CHARS = 200          # below this there is not enough text to judge anyone fairly
MIN_PAGE_CHARS = 40      # a page with less than this and an image is treated as a scan

_ocr = None


def clean_text(text: str) -> str:
    text = text.replace("\u00ad", "")                          # soft hyphen
    for bad, good in (("\u00e2\u20ac\u00a2", "\u2022"), ("\u00e2\u20ac\u2122", "'"), ("\u00e2\u20ac\u0153", '"'), ("\u00e2\u20ac\u009d", '"'),
                      ("\u00e2\u20ac\u201c", "-"), ("\u00e2\u20ac\u201d", "-"), ("\u00e2\u20ac", "-")):
        text = text.replace(bad, good)                         # UTF-8 bullets, quotes and dashes read as cp1252
    text = re.sub("ï¼.?", " - ", text)                         # mojibake of a full-width dash
    text = re.sub(r"Â(?=\s|$)|(?<=\s)Â", " ", text)            # mojibake of a non-breaking space
    text = unicodedata.normalize("NFKC", text)                 # ligatures, full-width forms, nbsp
    text = re.sub("[\u200b-\u200f\u2060\ufeff]", "", text)     # zero-width characters
    text = re.sub("[\u2010-\u2015\u2212]", "-", text)
    text = re.sub("[\u2018\u2019]", "'", text)
    text = re.sub("[\u201c\u201d]", '"', text)
    text = re.sub("[\u2022\u25cf\u25aa\u25e6\u00b7\uf0b7\uf0a7]", "\n- ", text)
    text = re.sub(r"([a-z])-\n([a-z])", r"\1\2", text)         # word broken across lines
    text = re.sub(r"[^\S\n]+", " ", text)
    return re.sub(r"\s*\n\s*", "\n", text).strip()


def _visible_text(page) -> tuple[str, int]:
    """Text a human reader can actually see, and how many characters were hidden.

    The page is rendered and every span is checked for contrast against its surroundings. That
    catches white-on-white keyword stuffing and invisible render modes, while leaving white text on
    a dark sidebar alone.
    """
    pix = page.get_pixmap(dpi=72, colorspace=pymupdf.csGRAY, annots=False)
    img = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.stride)[:, : pix.width]
    lines, hidden = [], 0
    for block in page.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT)["blocks"]:
        for line in block.get("lines", []):
            kept = []
            for span in line["spans"]:
                text = span["text"]
                if text.strip():
                    x0, y0, x1, y1 = span["bbox"]
                    box = img[max(int(y0), 0): int(y1) + 1, max(int(x0), 0): int(x1) + 1]
                    if span["size"] < 2 or box.size == 0 or int(box.max()) - int(box.min()) < 16:
                        # Lone punctuation can be too faint to register; it is not stuffing.
                        if re.search(r"\w\w", text):
                            hidden += len(text.strip())
                            continue
                kept.append(text)
            if kept:
                lines.append("".join(kept))
        lines.append("")
    return "\n".join(lines), hidden


def _ocr_page(page) -> str:
    global _ocr
    if _ocr is None:
        from rapidocr_onnxruntime import RapidOCR
        _ocr = RapidOCR()
    pix = page.get_pixmap(dpi=200, colorspace=pymupdf.csRGB)
    img = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)
    result, _ = _ocr(img)
    return "\n".join(r[1] for r in result or [])


def _pdf_date(doc) -> date | None:
    m = re.search(r"D:(\d{4})(\d{2})", (doc.metadata or {}).get("creationDate") or "")
    if m and 1 <= int(m[2]) <= 12:
        d = date(int(m[1]), int(m[2]), 1)
        if date(1995, 1, 1) <= d <= date.today():
            return d
    return None


def extract_pdf(data: bytes) -> dict:
    """Returns {status: ok|unreadable, reason, text, pages, flags, created}."""
    out = {"status": "unreadable", "reason": "", "text": "", "pages": 0, "flags": [], "created": None}
    if not data:
        return out | {"reason": "The file is empty (0 bytes)"}
    if len(data) > MAX_BYTES:
        return out | {"reason": f"The file is larger than {MAX_BYTES // 2**20} MB"}
    if b"%PDF" not in data[:1024]:
        return out | {"reason": "Not a PDF, although the file name says it is"}
    try:
        with pymupdf.open(stream=data, filetype="pdf") as doc:
            if doc.needs_pass and not doc.authenticate(""):
                return out | {"reason": "Password-protected PDF"}
            out["pages"], created = len(doc), _pdf_date(doc)
            out["created"] = created.isoformat() if created else None
            parts, hidden, ocr_pages = [], 0, 0
            for i, page in enumerate(doc):
                if i >= MAX_PAGES:
                    out["flags"].append(f"Only the first {MAX_PAGES} of {len(doc)} pages were read")
                    break
                rotation = page.rotation
                if rotation:
                    page.set_rotation(0)      # keeps text boxes and the rendered page aligned
                text, n = _visible_text(page)
                if rotation:
                    page.set_rotation(rotation)
                hidden += n
                if len(text.strip()) < MIN_PAGE_CHARS and (page.get_images() or page.get_drawings()):
                    try:
                        scanned = _ocr_page(page)
                    except Exception as e:
                        out["flags"].append(f"OCR failed on page {i + 1} ({type(e).__name__})")
                        scanned = ""
                    if len(scanned) > len(text.strip()):
                        text, ocr_pages = scanned, ocr_pages + 1
                parts.append(text)
    except Exception as e:
        return out | {"reason": f"Damaged PDF ({type(e).__name__})"}

    out["text"] = clean_text("\n".join(parts))
    if ocr_pages:
        out["flags"].append(f"Scanned: {ocr_pages} page(s) read with OCR, so check for misread text")
    if hidden >= 20:
        out["flags"].append(f"Hidden text ignored ({hidden} characters a reader cannot see)")
    if len(out["text"]) < MIN_CHARS:
        return out | {"reason": f"Almost no readable text ({len(out['text'])} characters)"}
    return out | {"status": "ok"}
