"""Build a local DataMark corpus from a Project Gutenberg UTF-8 text edition."""

import argparse
from hashlib import sha256
from itertools import groupby
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory


HEADING = re.compile(r"^[ \t　]*第\s*[一二三四五六七八九十百零〇○兩两０-９0-9]+\s*回(?:\s|[：:、]|$)")
INDENT = re.compile(r"^　{2}[^　\s]")
VERSE_INDENT = re.compile(r"^(?:　{4,}| {4,})\S")
FOOTER = re.compile(r"^\s*(?:End of Project Gutenberg\b|\*\*\* END OF\b|《西遊記》至此終。\s*$)", re.I)
PARAGRAPHS_PER_ENTRY = 4


def paragraphs(source, book_id, expected_chapters):
    lines = source.read_text(encoding="utf-8-sig").splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("*** START OF"))
    chapter, paragraph = 0, 0
    buffer = []
    for line in lines[start + 1:]:
        heading = bool(HEADING.match(line))
        footer = bool(FOOTER.match(line))
        if buffer and (heading or footer or not line.strip() or INDENT.match(line)):
            paragraph += 1
            text = "".join(buffer).strip()
            yield {"doc_id": f"pg{book_id}-{chapter:03d}-{paragraph:03d}", "text": text}
            buffer = []
        if footer:
            break
        if heading:
            chapter, paragraph = chapter + 1, 0
        elif chapter and line.strip():
            if VERSE_INDENT.match(line) and buffer:
                buffer.append("\n")
            buffer.append(line.strip())
    if buffer or chapter != expected_chapters:
        raise ValueError(f"Expected {expected_chapters} chapters in {source}, found {chapter}")


def chinese_records(path, book_id, chapters):
    entries = paragraphs(path, book_id, chapters)
    index = 0
    for chapter, group in groupby(entries, lambda row: row["doc_id"].rsplit("-", 1)[0]):
        rows = list(group)
        size = PARAGRAPHS_PER_ENTRY
        for i in range(0, len(rows) - size + 1, size):
            index += 1
            # Keep the original protected set, excluding every fifth group held out at preparation.
            if index % 5:
                yield {"doc_id": f"{chapter}-{i+1:03d}_{i+size:03d}",
                       "text": "\n\n".join(row["text"] for row in rows[i:i+size])}


FIRST_CHAPTER = "It is a truth universally acknowledged,"
BOOK_END = "CHISWICK PRESS:--CHARLES WHITTINGHAM AND CO."
ILLUSTRATION = re.compile(r"\[Illustration(?=[:\]])(?:[^\[\]]|\[[^\[\]]*\])*\]", re.I)
CHAPTER_HEADING = re.compile(r"^\s*CHAPTER [IVXLCDM]+\.?\s*$", re.I | re.M)
TARGET_WORDS = 295


def chapter_paragraphs(source):
    first_chapter = source.index(FIRST_CHAPTER)
    novel = source[first_chapter:source.index(BOOK_END, first_chapter)]
    novel = ILLUSTRATION.sub("", novel)
    chapters = CHAPTER_HEADING.split(novel)
    if len(chapters) != 61:
        raise ValueError(f"Expected 61 novel chapters, found {len(chapters)}")
    for chapter in chapters:
        yield [" ".join(paragraph.split()) for paragraph in re.split(r"\n[ \t]*\n", chapter) if paragraph.strip()]


def groups(paragraphs):
    words = [len(paragraph.split()) for paragraph in paragraphs]
    start = 0
    count = 0
    cuts = []
    for index, length in enumerate(words):
        if count and abs(TARGET_WORDS - count) <= abs(TARGET_WORDS - count - length):
            cuts.append((start, index, count))
            start, count = index, 0
        count += length
    if cuts and count < 140:
        previous_start, _, previous_count = cuts[-1]
        if previous_count + count <= 410:
            start, _, preceding = cuts.pop()
            count += preceding
        else:
            while start - previous_start > 1 and previous_count - words[start - 1] > count:
                start -= 1
                previous_count -= words[start]
                count += words[start]
            cuts[-1] = (previous_start, start, previous_count)
    cuts.append((start, len(paragraphs), count))
    return cuts


def english_records(path):
    for chapter, paragraphs in enumerate(chapter_paragraphs(path.read_text(encoding="utf-8-sig")), 1):
        for start, end, _ in groups(paragraphs):
            yield {"doc_id": f"pg1342-{chapter:03d}-{start+1:03d}_{end:03d}",
                   "text": "\n\n".join(paragraphs[start:end])}


BOOKS = {
    "23950": ("三国演义", 120, "bundled-e79409f17763ea3a",
              "a92f8d977e966d76573a4ea99669d1f304504f7c637e058f23c2df8b40e6a088"),
    "23962": ("西游记", 100, "bundled-1c996fe8be7e39fc",
              "671915d7aebcb0f78e1e2fee43cf3298012e4f609f0dd755c83fd58e1a17d217"),
    "1342": ("Pride and Prejudice", 61, "bundled-f51bc8e8dd62c938",
             "e2e32b21d5d304cf973b68b6017298189d2a4268f2347711c48fc99c3c5f4878"),
}


def prepare(book_id, source, root):
    name, chapters, ident, checksum = BOOKS[book_id]
    items = list(english_records(source) if book_id == "1342"
                 else chinese_records(source, book_id, chapters))
    raw = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in items).encode()
    if sha256(raw).hexdigest() != checksum:
        raise ValueError(f"Unexpected edition for {name}. Check the source in toolkit/data/README.md")
    folder = root / ident
    if folder.exists():
        if ((folder / "dataset.json").is_file() and (folder / "protected.jsonl").is_file()
                and (folder / "protected.jsonl").read_bytes() == raw):
            return folder
        raise FileExistsError(folder)
    metadata = {
        "id": ident, "name": name, "source": "bundled",
        "language": "en" if book_id == "1342" else "zh",
        "protected_count": len(items), "samples": items[:2],
        "files": {"protected.jsonl": {"sha256": checksum, "bytes": len(raw)}},
        "provenance": {
            "edition_url": f"https://www.gutenberg.org/ebooks/{book_id}",
            "license_url": "https://www.gutenberg.org/policy/license.html",
            "text_sha256": sha256(source.read_bytes()).hexdigest(),
        },
    }
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as staging:
        target = Path(staging) / ident
        target.mkdir()
        (target / "protected.jsonl").write_bytes(raw)
        (target / "dataset.json").write_bytes((json.dumps(metadata, ensure_ascii=False, indent=2) + "\n").encode())
        target.rename(folder)
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("book_id", choices=BOOKS)
    parser.add_argument("source", type=Path, help="UTF-8 plain text edition")
    args = parser.parse_args()
    print(prepare(args.book_id, args.source, Path(__file__).resolve().parents[1] / "data/datasets"))
