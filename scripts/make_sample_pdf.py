"""Generate data/sample/en_python_history.pdf: a 2-page text PDF built by hand (no extra deps)."""

import textwrap
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "data" / "sample" / "en_python_history.pdf"

PAGES = [
    [
        "A Short History of Python",
        "",
        "Python is a high-level, general-purpose programming language created by Guido van "
        "Rossum. He began working on it in December 1989 at CWI in the Netherlands as a "
        "successor to the ABC language. The first public release, version 0.9.0, was published "
        "in February 1991. The name comes from the British comedy group Monty Python, not "
        "from the snake.",
    ],
    [
        "Python 2 and Python 3",
        "",
        "Python 2.0 was released in October 2000 and added list comprehensions and a "
        "cycle-detecting garbage collector. Python 3.0, released in December 2008, was a major "
        "revision that was not fully backward compatible with Python 2. Python 2 reached end of "
        "life on 1 January 2020.",
        "",
        "Guido van Rossum served as Benevolent Dictator For Life until July 2018. The language "
        "is now governed by an elected five-member Steering Council. Design decisions are "
        "documented in Python Enhancement Proposals (PEPs); PEP 8 is the official style guide.",
    ],
]


def _escape(s: str) -> str:
    return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _content_stream(paragraphs: list[str]) -> bytes:
    lines: list[str] = []
    for para in paragraphs:
        lines.extend(textwrap.wrap(para, 80) or [""])
    ops = ["BT", "/F1 11 Tf", "14 TL", "72 740 Td"]
    ops += [f"({_escape(line)}) Tj T*" for line in lines]
    ops.append("ET")
    return "\n".join(ops).encode("latin-1")


def build_pdf(pages: list[list[str]]) -> bytes:
    n = len(pages)
    page_ids = [4 + 2 * i for i in range(n)]
    objects: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{' '.join(f'{p} 0 R' for p in page_ids)}] /Count {n} >>".encode(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for pid, paragraphs in zip(page_ids, pages, strict=True):
        stream = _content_stream(paragraphs)
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {pid + 1} 0 R >>".encode()
        )
        objects.append(f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream")

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    )
    return bytes(out)


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_bytes(build_pdf(PAGES))
    print(f"wrote {OUT}")
