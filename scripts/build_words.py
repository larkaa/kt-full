#!/usr/bin/env python3
"""Build corpus/words.txt (the LM word list) from public-domain Project Gutenberg books.

Word counts come from novels only, never from the typing corpus (corpus/v1.txt), so the LM
knows English, not the prompts. Runs once by hand; the result is committed and the LM never
touches the network.

    python scripts/build_words.py                 # download the books listed in BOOKS
    python scripts/build_words.py --books DIR     # use already-downloaded <id>.txt files
"""

from __future__ import annotations

import argparse
import re
import sys
import urllib.request
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from keytremor import corpus  # noqa: E402

MIRROR = "https://gutenberg.pglaf.org"
BOOKS = {  # Gutenberg ebook id: title (all public domain in the US)
    1342: "Pride and Prejudice", 1661: "The Adventures of Sherlock Holmes",
    98: "A Tale of Two Cities", 84: "Frankenstein", 11: "Alice's Adventures in Wonderland",
    74: "The Adventures of Tom Sawyer", 345: "Dracula", 2701: "Moby Dick",
    1260: "Jane Eyre", 768: "Wuthering Heights",
}
MIN_COUNT = 3
MAX_WORDS = 20000
START = re.compile(r"\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG.*?\*\*\*", re.S)
END = re.compile(r"\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG")


def book_path(book_id: int) -> str:
    s = str(book_id)
    dirs = "/".join(s[:-1]) if len(s) > 1 else "0"
    return f"{MIRROR}/{dirs}/{s}/{s}-0.txt"


def fetch(book_id: int) -> str:
    with urllib.request.urlopen(book_path(book_id), timeout=120) as r:
        return r.read().decode("utf-8", "replace")


def body(text: str) -> str:
    """Text between the Gutenberg START and END markers (licence boilerplate removed)."""
    m = START.search(text)
    text = text[m.end():] if m else text
    m = END.search(text)
    return text[:m.start()] if m else text


def count_words(texts) -> Counter:
    counts: Counter = Counter()
    for t in texts:
        # Apostrophes vanish when typed (no class for them): "don't" is typed "dont".
        t = re.sub(r"['’]", "", body(t))
        counts.update(w for w in re.split(r"[ .,]+", corpus.normalize(t)) if w)
    return counts


def render(counts: Counter) -> str:
    keep = [(w, c) for w, c in counts.most_common(MAX_WORDS) if c >= MIN_COUNT]
    head = ["# keytremor LM word list: word count, from these public-domain Project Gutenberg books:"]
    head += [f"#   {i}: {title}" for i, title in sorted(BOOKS.items())]
    head += [f"# Built by scripts/build_words.py (min count {MIN_COUNT}, top {MAX_WORDS}). "
             "Not derived from corpus/*.txt."]
    return "\n".join(head + [f"{w} {c}" for w, c in keep]) + "\n"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--books", type=Path, help="directory with <id>.txt files (skip download)")
    p.add_argument("--out", type=Path, default=REPO / "corpus" / "words.txt")
    a = p.parse_args()
    texts = [(a.books / f"{i}.txt").read_text(errors="replace") if a.books else fetch(i) for i in BOOKS]
    a.out.write_text(render(count_words(texts)))
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
