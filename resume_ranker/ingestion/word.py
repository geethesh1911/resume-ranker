"""Word files -> text. Reads .docx and .doc directly, so Word is not needed and macros never run.

Both readers return {text, hidden, unsure, created, images}. `hidden` counts characters a reader cannot see,
which are left out. `unsure` counts very light text on a background that could not be worked out, which is kept.
"""

from __future__ import annotations

import io
import posixpath
import struct
import zipfile
from bisect import bisect_right
from datetime import date

import olefile
from lxml import etree

MAX_PART = 50 * 1024 * 1024  # unpacked size of one part, against zip bombs
MAX_IMAGES = 15
WHITE = 255
_HIGHLIGHT = {
    "black": 0,
    "darkBlue": 14,
    "darkRed": 38,
    "darkGreen": 75,
    "darkMagenta": 52,
    "darkCyan": 90,
    "blue": 29,
    "red": 76,
    "darkYellow": 113,
    "darkGray": 128,
    "magenta": 105,
    "green": 150,
    "cyan": 179,
    "lightGray": 192,
    "yellow": 226,
}


class Locked(Exception):
    """The file needs a password."""


class NotWord(Exception):
    """The container is valid, but it does not hold a Word document this module can read."""


def _plausible(year: int, month: int) -> date | None:
    if 1 <= month <= 12 and 1995 <= year <= date.today().year:
        d = date(year, month, 1)
        return d if d <= date.today() else None
    return None


# ---------- .docx ----------


def _ln(el) -> str:
    return el.tag.rsplit("}", 1)[-1] if isinstance(el.tag, str) else ""


def _child(el, *names):
    """First match for a path of local names. Local names work for both flavours of the format."""
    for name in names:
        el = next((c for c in el if _ln(c) == name), None) if el is not None else None
    return el


def _attr(el, name: str = "val") -> str | None:
    if el is None:
        return None
    return next((v for k, v in el.attrib.items() if k.rsplit("}", 1)[-1] == name), None)


def _on(el) -> bool | None:
    return None if el is None else (_attr(el) or "true").lower() not in ("0", "false", "off")


def _gray(value: str | None) -> int | None:
    try:
        r, g, b = bytes.fromhex(value or "")
    except ValueError:
        return None
    return round(0.299 * r + 0.587 * g + 0.114 * b)


def _shade(props, outer):
    """Background brightness set by a shading element, else the one around it. None means unknown."""
    shd = _child(props, "shd")
    if shd is None:
        return outer
    value = _attr(shd, "color") if _attr(shd) == "solid" else _attr(shd, "fill")
    if value in (None, "auto"):
        return None if _attr(shd, "themeFill") else outer
    return _gray(value)


class _Docx:
    def __init__(self, data: bytes):
        self.zip = zipfile.ZipFile(io.BytesIO(data))
        self.names = set(self.zip.namelist())
        self.hidden = self.unsure = 0
        rels = self.rels("")
        self.main = next((t for kind, t in rels if kind == "officeDocument"), "word/document.xml")
        if self.main not in self.names or not self.main.startswith("word/"):
            raise NotWord
        self.styles, self.shaded_tables, self.defaults = {}, set(), {}
        self.default_paragraph = None
        parts = self.rels(self.main)
        self.load_styles(next((t for kind, t in parts if kind == "styles"), ""))
        self.headers = sorted({t for kind, t in parts if kind == "header"})
        self.footers = sorted({t for kind, t in parts if kind == "footer"})
        self.pictures = [t for kind, t in parts if kind == "image" and t in self.names]

    def read(self, name: str) -> bytes:
        with self.zip.open(name) as f:
            data = f.read(MAX_PART + 1)
        if len(data) > MAX_PART:
            raise ValueError("part too large")
        return data

    def xml(self, name: str):
        parser = etree.XMLParser(resolve_entities=False, no_network=True, load_dtd=False, huge_tree=False)
        return etree.fromstring(self.read(name), parser)

    def rels(self, part: str) -> list[tuple[str, str]]:
        folder, name = posixpath.split(part)
        path = posixpath.join(folder, "_rels", name + ".rels")
        if path not in self.names:
            return []
        out = []
        for r in self.xml(path):
            if _ln(r) == "Relationship" and r.get("TargetMode") != "External":
                target = r.get("Target") or ""
                target = (
                    target.lstrip("/") if target.startswith("/") else posixpath.normpath(posixpath.join(folder, target))
                )
                out.append(((r.get("Type") or "").rsplit("/", 1)[-1], target))
        return out

    # Formatting that decides whether a reader can see a run.
    def props(self, rpr) -> dict:
        out = {}
        if rpr is not None:
            hidden, color, size = _on(_child(rpr, "vanish")), _attr(_child(rpr, "color")), _attr(_child(rpr, "sz"))
            if hidden is not None:
                out["vanish"] = hidden
            if color:
                out["color"] = color
            if size:
                out["size"] = size
            if _child(rpr, "shd") is not None:
                out["shade"] = _shade(rpr, None)
            highlight = _attr(_child(rpr, "highlight"))
            if highlight and highlight != "none":
                out["shade"] = _HIGHLIGHT.get(highlight, WHITE)
        return out

    def load_styles(self, name: str) -> None:
        if name not in self.names:
            return
        root = self.xml(name)
        self.defaults = self.props(_child(root, "docDefaults", "rPrDefault", "rPr"))
        for s in root:
            if _ln(s) == "style":
                key = _attr(s, "styleId")
                self.styles[key] = (_attr(_child(s, "basedOn")), self.props(_child(s, "rPr")), _child(s, "pPr"))
                if _attr(s, "type") == "table" and any(_ln(e) == "shd" for e in s.iter()):
                    self.shaded_tables.add(key)
                if _attr(s, "type") == "paragraph" and _attr(s, "default") in ("1", "true"):
                    self.default_paragraph = key

    def chain(self, key: str | None) -> list:
        out, seen = [], set()
        while key in self.styles and key not in seen:
            seen.add(key)
            out.append(self.styles[key])
            key = self.styles[key][0]
        return out[::-1]  # base style first

    def visible(self, text: str, fmt: dict, background: int | None) -> bool:
        n = len(text.strip())
        if not n:
            return True
        size = fmt.get("size", "")
        if fmt.get("vanish") or (size.isdigit() and int(size) < 4):  # half-points
            self.hidden += n
            return False
        ink = _gray(fmt.get("color"))
        background = fmt.get("shade", background)
        if ink is not None and background is None and ink >= 240:
            self.unsure += n
        elif ink is not None and background is not None and abs(ink - background) < 16:
            self.hidden += n
            return False
        return True

    def blocks(self, el, background: int | None) -> list[str]:
        """Lines of text under a body, table cell, header or text box, in reading order."""
        out = []
        for c in el:
            name = _ln(c)
            if name == "p":
                out += self.paragraph(c, background)
            elif name == "tbl":
                inside = None if _attr(_child(c, "tblPr", "tblStyle")) in self.shaded_tables else background
                out += self.blocks(c, _shade(_child(c, "tblPr"), inside))
            elif name == "tc":
                out += self.blocks(c, _shade(_child(c, "tcPr"), background))
            elif name == "AlternateContent":
                out += self.blocks(self.choice(c), background)
            elif name in ("tr", "sdt", "sdtContent", "ins", "moveTo", "customXml", "smartTag"):
                out += self.blocks(c, background)
        return out

    @staticmethod
    def choice(el):
        """The same shape is often stored twice, once per Word version. Reads one copy."""
        found = _child(el, "Choice")
        return found if found is not None else (_child(el, "Fallback") if _child(el, "Fallback") is not None else [])

    def paragraph(self, p, background: int | None) -> list[str]:
        ppr = _child(p, "pPr")
        styles = self.chain(_attr(_child(ppr, "pStyle")) or self.default_paragraph)
        fmt = dict(self.defaults)
        for _, run, para in styles:
            fmt |= run
            background = _shade(para, background)
        background = _shade(ppr, background)
        line, boxes = [], []

        def walk(el, fmt):
            for c in el:
                name = _ln(c)
                if name in ("del", "moveFrom", "pPr", "rPr", "instrText"):  # deleted tracked changes, field codes
                    continue
                if name == "r":
                    rpr, own = _child(c, "rPr"), dict(fmt)
                    for _, run, _ in self.chain(_attr(_child(rpr, "rStyle"))):
                        own |= run
                    walk(c, own | self.props(rpr))
                elif name == "t":
                    text = c.text or ""
                    if self.visible(text, fmt, background):
                        line.append(text)
                elif name in ("tab", "ptab"):
                    line.append(" ")
                elif name in ("br", "cr"):
                    line.append("\n")
                elif name == "noBreakHyphen":
                    line.append("-")
                elif name == "txbxContent":
                    boxes.extend(self.blocks(c, None))  # shape fills are not resolved
                elif name == "AlternateContent":
                    walk(self.choice(c), fmt)
                elif name == "anchor" and any(_ln(d) == "docPr" and d.get("hidden") in ("1", "true") for d in c):
                    continue
                else:
                    walk(c, fmt)

        walk(p, fmt)
        text = "".join(line)
        numbered = any(_child(x, "numPr") is not None for x in (ppr, *(s[2] for s in styles)) if x is not None)
        return [("- " if numbered and text.strip() else "") + text, *boxes]

    def saved(self) -> date | None:
        if "docProps/core.xml" not in self.names:
            return None
        found = {_ln(e): e.text or "" for e in self.xml("docProps/core.xml")}
        for key in ("modified", "created"):  # a file made from a template keeps the template's creation date
            value = found.get(key, "")
            if value[:4].isdigit() and value[5:7].isdigit():
                d = _plausible(int(value[:4]), int(value[5:7]))
                if d:
                    return d
        return None

    def images(self):
        for name in self.pictures[:MAX_IMAGES]:
            yield self.read(name)


def read_docx(data: bytes) -> dict:
    d = _Docx(data)
    root = d.xml(d.main)
    body = _child(root, "body")
    if body is None:
        raise NotWord
    page = None if _child(root, "background") is not None else WHITE
    edges = []
    for names in (d.headers, d.footers):  # first-page and running headers often repeat each other
        seen = []
        for n in names:
            if n in d.names:
                seen += [line for line in d.blocks(d.xml(n), page) if line not in seen]
        edges.append(seen)
    lines = edges[0] + d.blocks(body, page) + edges[1]
    return {
        "text": "\n".join(lines),
        "hidden": d.hidden,
        "unsure": d.unsure,
        "created": d.saved(),
        "images": d.images(),
    }


# ---------- .doc (Word 97 to 2003) ----------

_OPERAND = {0: 1, 1: 1, 2: 2, 3: 4, 4: 2, 5: 2, 7: 3}
_SHADING = (b"\x4d\xc6", b"\x12\xd6", b"\x16\xd6", b"\x0c\xd6", b"\x71\xca", b"\x0c\x2a", b"\x2d\x44", b"\x66\x48")
_SPACED = str.maketrans(
    {
        "\r": "\n",
        "\x07": "\n",
        "\x0b": "\n",
        "\x0c": "\n",
        "\t": " ",
        "\x1e": "-",
        "\x1f": None,
        **{chr(c): None for c in (0, 1, 2, 3, 4, 5, 6, 8)},
    }
)


def _look(grpprl: bytes) -> str:
    """'' for normal text, or 'hidden', 'deleted' or 'light'."""
    out, i = "", 0
    while i + 2 <= len(grpprl):
        code = int.from_bytes(grpprl[i : i + 2], "little")
        i += 2
        kind = code >> 13
        size = 1 + grpprl[i] if kind == 6 and i < len(grpprl) else _OPERAND.get(kind, 1)
        value = grpprl[i : i + size]
        i += size
        if not value:
            break
        if code == 0x0800 and value[0]:
            return "deleted"
        if (code == 0x083C and value[0] in (1, 0x81)) or (code == 0x4A43 and int.from_bytes(value, "little") < 4):
            out = "hidden"
        elif out != "hidden" and code == 0x2A42:
            out = "light" if value[0] == 8 else ""
        elif out != "hidden" and code == 0x6870 and len(value) == 4:
            out = "light" if not value[3] and _gray(value[:3].hex()) >= 240 else ""
    return out


def _char_runs(word: bytes, table: bytes, fc: int, size: int) -> tuple[list[int], list[str]]:
    """Start offsets of formatting runs, and how each looks."""
    starts, looks, n = [], [], (size - 4) // 8
    for k in range(max(n, 0)):
        page = (int.from_bytes(table[fc + 4 * (n + 1) + 4 * k :][:4], "little") & 0x3FFFFF) * 512
        block = word[page : page + 512]
        if len(block) < 512:
            continue
        count = block[511]
        for j in range(min(count, 101)):
            at = 2 * block[4 * (count + 1) + j]
            starts.append(int.from_bytes(block[4 * j : 4 * j + 4], "little"))
            looks.append(_look(block[at + 1 : at + 1 + block[at]]) if at else "")
    order = sorted(range(len(starts)), key=starts.__getitem__)
    return [starts[i] for i in order], [looks[i] for i in order]


def read_doc(data: bytes) -> dict:
    with olefile.OleFileIO(io.BytesIO(data)) as ole:
        if ole.exists("EncryptedPackage"):
            raise Locked
        if not ole.exists("WordDocument"):
            raise NotWord
        word = ole.openstream("WordDocument").read()
        magic, version = struct.unpack_from("<HH", word, 0)
        if magic != 0xA5EC or version < 0xC1:
            raise NotWord
        flags = struct.unpack_from("<H", word, 0x0A)[0]
        if flags & 0x0100:
            raise Locked
        table = ole.openstream("1Table" if flags & 0x0200 else "0Table").read()
        extra = ole.openstream("Data").read() if ole.exists("Data") else b""
        meta = ole.get_metadata()
        created = None
        for when in (meta.last_saved_time, meta.create_time):
            created = created or (_plausible(when.year, when.month) if when else None)

    main, notes, heads, macros, comments, ends, boxes = struct.unpack_from("<7i", word, 0x4C)
    chpx, chpx_size = struct.unpack_from("<II", word, 0xFA)
    clx, clx_size = struct.unpack_from("<II", word, 0x1A2)
    starts, looks = _char_runs(word, table, chpx, chpx_size)

    # The piece table says where each stretch of text is stored.
    i, end, pieces = clx, clx + clx_size, []
    while i < end and table[i] == 1:
        i += 3 + struct.unpack_from("<H", table, i + 1)[0]
    if i >= end or table[i] != 2:
        raise ValueError("no piece table")
    size = struct.unpack_from("<I", table, i + 1)[0]
    n = (size - 4) // 12
    cps = struct.unpack_from(f"<{n + 1}I", table, i + 5)
    for k in range(n):
        fc = struct.unpack_from("<I", table, i + 5 + 4 * (n + 1) + 8 * k + 2)[0]
        narrow = bool(fc & 0x40000000)
        pieces.append((cps[k], cps[k + 1], (fc & 0x3FFFFFFF) // (2 if narrow else 1), 1 if narrow else 2))

    # With no shading and no text boxes anywhere, light text can only be sitting on a white page.
    plain = boxes == 0 and not any(s in word or s in extra for s in _SHADING)
    count = {"hidden": 0, "light": 0}

    def story(first: int, length: int) -> str:
        out, fields = [], []  # fields holds one flag per open field: still in its code?
        for a, b, at, width in pieces:
            lo, hi = max(a, first), min(b, first + length)
            if lo >= hi:
                continue
            pos, stop = at + (lo - a) * width, at + (hi - a) * width
            while pos < stop:
                r = bisect_right(starts, pos)
                cut = min(stop, starts[r]) if r < len(starts) else stop
                cut += (cut - pos) % width
                look = looks[r - 1] if r else ""
                for ch in word[pos:cut].decode("cp1252" if width == 1 else "utf-16-le", errors="replace"):
                    if ch == "\x13":
                        fields.append(True)
                    elif ch == "\x14" and fields:
                        fields[-1] = False
                    elif ch == "\x15" and fields:
                        fields.pop()
                    elif not any(fields) and look != "deleted":
                        if look and ch > " ":
                            count[look] += 1
                            if look == "hidden" or plain:
                                continue
                        out.append(ch)
                pos = cut
        return "".join(out).translate(_SPACED)

    after = main + notes + heads + macros + comments + ends
    text = "\n".join([story(main + notes, heads), story(0, main), story(after, boxes)])
    light = count["light"]
    return {
        "text": text,
        "hidden": count["hidden"] + (light if plain else 0),
        "unsure": 0 if plain else light,
        "created": created,
        "images": iter(()),
    }
