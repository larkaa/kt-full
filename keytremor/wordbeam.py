"""Word-level decoder: segment a line into words and pick each word from the word list.

The input is lm.char_probs(probas): one row of 29 character probabilities per keystroke left
after decoded ⌫ / ⏎. A dynamic program over the keystrokes decides where the delimiters are
(space, comma, period), using each keystroke's own delimiter probability, so a word boundary is
placed only where the classifier gives it some confidence and where the words on both sides are
plausible. Each letter span [i, j) is scored against every listed word of length j - i at once:

    word score = sum of log classifier probabilities of its letters + LM_WEIGHT * log P(word)

with P(word) from lm.LM.word_logp (unigram frequency mixed with the character model). The best
listed word competes with an out-of-list word: the classifier's top letter per keystroke, scored
by the character model alone, so a word the list lacks can still come out.

Like the character beam (lm.beam_search) every keystroke yields exactly one character. Nothing
here was tuned on recorded data: the shared constants live in keytremor.lm.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from keytremor import lm as klm

MAX_WORD = 20  # longest letter span tried as one word
LETTER_IDX = np.arange(26)
DELIMS = {" ": 26, ".": 27, ",": 28}
START, WORD, SPACE, PUNCT = range(4)


@dataclass
class Lexicon:
    """Listed words grouped by length: letter indices (V_L, L) and LM log probability (V_L,)."""
    words: dict[int, list[str]]
    idx: dict[int, np.ndarray]
    prior: dict[int, np.ndarray]


def lexicon(model: klm.LM) -> Lexicon:
    by_len: dict[int, list[str]] = {}
    for w in model.unigram:
        if len(w) <= MAX_WORD:
            by_len.setdefault(len(w), []).append(w)
    idx = {n: np.array([[ord(c) - 97 for c in w] for w in ws], dtype=np.int64) for n, ws in by_len.items()}
    prior = {n: np.array([model.word_logp(w) for w in ws]) for n, ws in by_len.items()}
    return Lexicon(by_len, idx, prior)


@lru_cache(maxsize=1)
def default_lexicon() -> Lexicon:
    return lexicon(klm.default())


def span_table(logp: np.ndarray, lex: Lexicon, model: klm.LM) -> dict[tuple[int, int], tuple[float, str]]:
    """Best (score, word) for every letter span [i, j) up to MAX_WORD long."""
    m = len(logp)
    letters = logp[:, :26]
    top = letters.argmax(axis=1)
    top_lp = letters.max(axis=1)
    out: dict[tuple[int, int], tuple[float, str]] = {}
    for n in range(1, min(MAX_WORD, m) + 1):
        starts = m - n + 1
        best_s = np.full(starts, -np.inf)
        best_w: list[str | None] = [None] * starts
        if n in lex.idx:
            emit = sum(letters[k:k + starts][:, lex.idx[n][:, k]] for k in range(n))  # (starts, V_n)
            total = emit + klm.LM_WEIGHT * lex.prior[n][None, :]
            arg = total.argmax(axis=1)
            best_s = total[np.arange(starts), arg]
            best_w = [lex.words[n][a] for a in arg]
        for i in range(starts):
            oov = "".join(chr(97 + c) for c in top[i:i + n])
            s = float(top_lp[i:i + n].sum()) + klm.LM_WEIGHT * model.word_logp(oov)
            if s > best_s[i]:
                out[(i, i + n)] = (s, oov)
            else:
                out[(i, i + n)] = (float(best_s[i]), best_w[i])
    return out


def delim_trans(kind: int, c: str) -> float:
    if kind == WORD:
        return klm.DELIM_AFTER_WORD[c]
    if c == " " and kind == PUNCT:
        return klm.P_SPACE_AFTER_PUNCT
    return klm.P_OTHER_DELIM


def decode_text(p: np.ndarray, model: klm.LM | None = None, lex: Lexicon | None = None) -> str:
    """Best text for (m, 29) character probabilities: exactly m characters."""
    model = model or klm.default()
    lex = lex or (default_lexicon() if model is klm.default() else lexicon(model))
    m = len(p)
    if not m:
        return ""
    logp = np.log(np.maximum(p, klm.FLOOR))
    spans = span_table(logp, lex, model)
    best = np.full((m + 1, 4), -np.inf)
    back: dict[tuple[int, int], tuple[int, int, str]] = {}
    best[0, START] = 0.0
    after_punct = klm.LM_WEIGHT * math.log(klm.P_LETTER_AFTER_PUNCT)
    for i in range(m + 1):
        for kind in range(4):
            here = best[i, kind]
            if here == -np.inf:
                continue
            if i < m:
                for c, j in DELIMS.items():
                    s = here + logp[i, j] + klm.LM_WEIGHT * math.log(delim_trans(kind, c))
                    nk = SPACE if c == " " else PUNCT
                    if s > best[i + 1, nk]:
                        best[i + 1, nk], back[(i + 1, nk)] = s, (i, kind, c)
            if kind == WORD:
                continue
            bonus = after_punct if kind == PUNCT else 0.0
            for j in range(i + 1, min(m, i + MAX_WORD) + 1):
                ws, word = spans[(i, j)]
                s = here + ws + bonus
                if s > best[j, WORD]:
                    best[j, WORD], back[(j, WORD)] = s, (i, kind, word)
    pos, kind = m, int(best[m].argmax())
    parts: list[str] = []
    while pos > 0:
        prev, pk, piece = back[(pos, kind)]
        parts.append(piece)
        pos, kind = prev, pk
    return "".join(reversed(parts))
