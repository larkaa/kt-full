#!/usr/bin/env python3
"""Build corpus/v2.txt: real English words chosen so the 31 key classes come out as flat as
real words allow.

Prose spends ~95% of each typed minute on classes the model already knows (space, e, t, a...)
and leaves x, j, z, q, k starved. v2 picks words greedily from the LM word list
(corpus/words.txt, public-domain novels) to fill the letters that are furthest below a flat
share, prefers common words, caps repeats, and gives a bonus to words that put a rare letter
next to a neighbour it has not had yet (digraph variety for the context model). Words are
grouped into short phrases ending in a comma or a period, so the text keeps word chunking
(read a word, type it as a burst) and the punctuation classes get their share.

Deterministic: same words.txt → same v2.txt. Run once by hand; the result is committed.

    python scripts/build_v2.py [--chars 11000] [--out corpus/v2.txt]
"""

from __future__ import annotations

import argparse
import math
import re
import string
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from keytremor import corpus  # noqa: E402

LETTERS = string.ascii_lowercase
MIN_COUNT = 5          # a word must appear at least this often in the novels
MAX_USES = 4           # each word at most this many times in v2
MIN_LEN, MAX_LEN = 2, 11
SHORTLIST = 60         # candidates re-scored with the digraph bonus
DIGRAPH_BONUS = 0.5    # per new (rare letter, neighbour) pair, in units of the letter score
COMMON_WEIGHT = 0.06   # score × (1 + COMMON_WEIGHT · log(count)): prefer everyday words
RARE = set("qxjzkvbyp")  # the rarest letters in the v1 sessions
PHRASE_LENS = (4, 5, 3, 6, 4, 5)
TWO_LETTER = set("of to in is it at be by he we my me no so go do up an as or on us if am".split())
ROMAN = re.compile(r"^[ivxlcdm]+$")
NOT_WORDS = set("mr mrs dr st th nd rd esq lbs hev ye ere thee thy thou tis twas hast doth que sex havnt szgany becuz".split())


def wordlike(w: str) -> bool:
    """A plain English word: no roman numerals, abbreviations or archaic forms, has a vowel."""
    if len(w) == 2:
        return w in TWO_LETTER
    return (w not in NOT_WORDS and not ROMAN.match(w) and re.search("[aeiouy]", w) is not None)


def load_pool(path: Path) -> tuple[list[str], np.ndarray]:
    words, counts = [], []
    for line in path.read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        w, c = line.split()
        if int(c) >= MIN_COUNT and MIN_LEN <= len(w) <= MAX_LEN and set(w) <= set(LETTERS) \
                and wordlike(w):
            words.append(w)
            counts.append(int(c))
    return words, np.array(counts, float)


def letter_matrix(words: list[str]) -> np.ndarray:
    m = np.zeros((len(words), 26))
    for i, w in enumerate(words):
        for c in w:
            m[i, ord(c) - 97] += 1
    return m


def rare_pairs(word: str) -> set[tuple[str, str]]:
    return {(a, b) for a, b in zip(word, word[1:]) if a in RARE or b in RARE}


def pick_words(n_chars: int, words: list[str], counts: np.ndarray) -> list[str]:
    m = letter_matrix(words)
    lens = m.sum(axis=1)
    prior = 1 + COMMON_WEIGHT * np.log(counts)
    have = np.zeros(26)
    uses = np.zeros(len(words), int)
    seen: set[tuple[str, str]] = set()
    out, total = [], 0
    while total < n_chars:
        target = (have.sum() + 8) / 26
        deficit = np.maximum(0.0, target - have)
        score = (m @ deficit) / lens * prior
        score[uses >= MAX_USES] = -math.inf
        short = np.argsort(-score, kind="stable")[:SHORTLIST]
        best = max(short, key=lambda i: (score[i] * (1 + DIGRAPH_BONUS * len(rare_pairs(words[i]) - seen)), -i))
        w = words[best]
        out.append(w)
        uses[best] += 1
        have += m[best]
        seen |= rare_pairs(w)
        total += len(w) + 1
    return out


def phrases(words: list[str]) -> str:
    """Group into short phrases: 'w w w w, w w w w w. ...' (comma and period alternate)."""
    parts, i, k = [], 0, 0
    while i < len(words):
        n = PHRASE_LENS[k % len(PHRASE_LENS)]
        end = "," if k % 2 == 0 else "."
        parts.append(" ".join(words[i:i + n]) + end)
        i, k = i + n, k + 1
    text = " ".join(parts)
    return text[:-1] + "." if text.endswith(",") else text


def build(n_chars: int, words_path: Path) -> str:
    words, counts = load_pool(words_path)
    return corpus.normalize(phrases(pick_words(n_chars, words, counts)))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--chars", type=int, default=11000)
    p.add_argument("--words", type=Path, default=REPO / "corpus" / "words.txt")
    p.add_argument("--out", type=Path, default=REPO / "corpus" / "v2.txt")
    a = p.parse_args(argv)
    text = build(a.chars, a.words)
    a.out.write_text(text + "\n")
    print(f"wrote {a.out}: {len(text)} chars, {len(corpus.prompts(text))} prompt lines")
    return 0


if __name__ == "__main__":
    sys.exit(main())
