"""Reading .docx and .doc files. The files in tests/data were saved by Word and describe an invented person."""

import io
import shutil
import zipfile
from pathlib import Path

import pymupdf
import pytest

from resume_ranker.ingestion import store
from resume_ranker.ingestion.extract import extract
from resume_ranker.ingestion.parse import parse_resume

DATA = Path(__file__).parent / "data"
W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
FILLER = (
    "<w:p><w:r><w:t>"
    + "Prepared monthly financial statements and reconciled the general ledger. " * 4
    + "</w:t></w:r></w:p>"
)


def docx(body, extra=None, head=""):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("word/document.xml", f"{head}<w:document {W}><w:body>{FILLER}{body}</w:body></w:document>")
        for name, data in (extra or {}).items():
            z.writestr(name, data)
    return buf.getvalue()


def run(text, props=""):
    return f"<w:p><w:r><w:rPr>{props}</w:rPr><w:t>{text}</w:t></w:r></w:p>"


WHITE = '<w:color w:val="FFFFFF"/>'


@pytest.mark.parametrize("name", ["resume.docx", "resume.doc"])
def test_file_saved_by_word(name):
    out = extract((DATA / name).read_bytes())
    text = out["text"]
    assert out["status"] == "ok" and out["created"]
    for seen in (
        "jordan@example.com",
        "QuickBooks",
        "caf\u00e9",
        "\u03a9",
        "Portfolio link",
        "Microsoft Excel",
        "GAAP and payroll",
    ):
        assert seen in text
    # hidden, white, tiny, deleted, and the address behind a link
    for unseen in ("Kubernetes", "Haskell", "Fortran", "Prolog", "secret-target", "HYPERLINK"):
        assert unseen not in text
    assert any("Hidden text ignored" in f for f in out["flags"])
    r = parse_resume(out)
    assert r["years"] == 4.0 and "jordan" not in str([c[1] for c in r["chunks"]]).lower()


@pytest.mark.parametrize("name", ["sidebar.docx", "sidebar.doc"])
def test_white_text_in_a_coloured_shape_is_kept_once_and_flagged(name):
    out = extract((DATA / name).read_bytes())
    assert out["text"].count("Certified Public Accountant sidebar") == 1
    assert any("Very light text" in f for f in out["flags"])


def test_white_text_needs_a_dark_background():
    cell = "<w:tbl><w:tr><w:tc><w:tcPr><w:shd w:val='clear' w:fill='{}'/></w:tcPr>{}</w:tc></w:tr></w:tbl>"
    out = extract(
        docx(
            cell.format("1F3864", run("Certified Public Accountant", WHITE))
            + cell.format("FFFFFF", run("Kubernetes Terraform Golang", WHITE))
        )
    )
    assert "Certified Public Accountant" in out["text"] and "Kubernetes" not in out["text"]
    assert out["flags"] == ["Hidden text ignored (27 characters a reader cannot see)"]


def test_hidden_through_a_style_and_shown_again():
    styles = (
        f"<w:styles {W}><w:style w:type='paragraph' w:styleId='A'><w:rPr><w:vanish/></w:rPr></w:style>"
        "<w:style w:type='paragraph' w:styleId='B'><w:basedOn w:val='A'/></w:style></w:styles>"
    )
    rels = '<Relationships><Relationship Type="x/styles" Target="styles.xml"/></Relationships>'
    para = "<w:p><w:pPr><w:pStyle w:val='B'/></w:pPr><w:r><w:rPr>{}</w:rPr><w:t>{}</w:t></w:r></w:p>"
    out = extract(
        docx(
            para.format("", "Kubernetes") + para.format("<w:vanish w:val='0'/>", "Payroll specialist"),
            {"word/styles.xml": styles, "word/_rels/document.xml.rels": rels},
        )
    )
    assert "Kubernetes" not in out["text"] and "Payroll specialist" in out["text"]


def test_tracked_changes_and_content_controls():
    out = extract(
        docx(
            "<w:sdt><w:sdtContent>" + run("Inside a content control") + "</w:sdtContent></w:sdt>"
            "<w:p><w:ins><w:r><w:t>Inserted text</w:t></w:r></w:ins><w:moveFrom><w:r><w:t>Moved away</w:t></w:r></w:moveFrom></w:p>"
        )
    )
    assert (
        "Inside a content control" in out["text"] and "Inserted text" in out["text"] and "Moved away" not in out["text"]
    )


def test_scan_pasted_into_word_uses_ocr():
    pytest.importorskip("rapidocr_onnxruntime")
    page = pymupdf.open().new_page()
    page.insert_textbox(
        (50, 50, 550, 800), "Senior Accountant at a manufacturer. Reconciled accounts in QuickBooks.\n" * 5, fontsize=11
    )
    data = docx(
        "",
        {
            "word/media/a.png": page.get_pixmap(dpi=150).tobytes("png"),
            "word/_rels/document.xml.rels": '<Relationships><Relationship Type="x/image" Target="media/a.png"/></Relationships>',
        },
    )
    out = extract(_without_filler(data))
    assert out["status"] == "ok" and "QuickBooks" in out["text"] and any("OCR" in f for f in out["flags"])


def _without_filler(data):
    src, buf = zipfile.ZipFile(io.BytesIO(data)), io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for n in src.namelist():
            z.writestr(n, src.read(n).replace(FILLER.encode(), b""))
    return buf.getvalue()


@pytest.mark.parametrize("name", ["resume.docx", "resume.doc"])
def test_damaged_files_are_reported_not_raised(name):
    data = (DATA / name).read_bytes()
    for cut in range(600, len(data), len(data) // 25):
        assert extract(data[:cut])["status"] in ("ok", "unreadable")
        assert extract(data[:cut] + b"\xff" * 64 + data[cut + 64 :])["status"] in ("ok", "unreadable")


def test_hostile_xml():
    bomb = (
        '<!DOCTYPE d [<!ENTITY a "Kubernetes ">'
        + "".join(f'<!ENTITY {c} "{f"&{p};" * 10}">' for p, c in zip("abcdefgh", "bcdefghi"))
        + "]>"
    )
    out = extract(docx(run("&i;"), head=bomb))
    assert "Kubernetes" not in out["text"]
    out = extract(docx("<w:p/>" + " " * (51 * 1024 * 1024)))
    assert out["status"] == "unreadable" and "Damaged" in out["reason"]


@pytest.mark.parametrize(
    "data,reason",
    [
        (rb"{\rtf1 hello}", "RTF"),
        (b"<html>resume</html>", "Not a PDF or Word file"),
        (b"", "empty"),
        (b"PK\x03\x04 cut short", "Damaged Word file"),
    ],
)
def test_other_files_get_a_reason(data, reason):
    assert reason in extract(data)["reason"]


def test_folder_listing_and_wrong_extensions(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "CACHE", tmp_path / "cache")
    folder = tmp_path / "cv"
    folder.mkdir()
    shutil.copy(DATA / "resume.docx", folder / "wrong.pdf")
    shutil.copy(DATA / "resume.doc", folder / "Old.DOC")
    (folder / "~$Old.doc").write_bytes(b"lock")
    (folder / "notes.txt").write_text("x")
    store.ingest(folder)
    records = store.load(folder)
    assert [(r["file"], r["status"]) for r in records] == [("Old.DOC", "ok"), ("wrong.pdf", "ok")]
    assert records[0]["text_hash"] == records[1]["text_hash"]  # sent in two formats, counted once
