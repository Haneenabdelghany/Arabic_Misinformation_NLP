"""passage_input.py - truncation-aware input construction for the stance model.

Why this file exists
--------------------
``results/haneen_arastance_full_data_20261218T141130608574Z/run_manifest.json``
records the pair-length audit taken before training:

    "untruncated_pair_length_quantiles": {"0.5": 708, "0.9": 3407,
                                          "0.95": 6696, "0.99": 37375, "1.0": 46190}
    "truncation_rates_percent": {"128": 95.624, "192": 91.23, "256": 85.612,
                                 "384": 72.499, "512": 61.423}

Training used ``max_length=256`` with ``truncation='only_first'``, so in 85.6%
of pairs the article was cut to roughly 250 tokens while the claim and the four
stance prompts were kept whole. The README now says it in its own words: "Most
articles are longer than the 256-token limit ... so much of each article is cut
off." The model is being asked to judge a document it cannot see.

What this module builds
-----------------------
One function, three premise modes, plus an audit that uses the same keys as the
manifest so the two can be compared line for line.

* ``mode="best_chunk"`` (default, no trainer change): split the row's own
  article into overlapping token windows and keep the single window with the
  highest claim-term overlap. One premise per row, so the 4-prompts-per-row
  contract of ``full_data_encode_rows`` is unchanged, and the label still
  belongs to the premise because the premise comes from the row's own article.
* ``mode="chunks"`` (better recall, needs a pooling change at evaluation):
  every window of the row's own article becomes its own training example with
  the row's label; at evaluation the four prompt scores are max-pooled across
  the windows of a row (``maxpool_prompt_scores``).
* ``mode="corpus_passage"`` (only when Jana's corpus is the text of record):
  the premise is a passage retrieved from the evidence corpus, but only a
  passage that belongs to the row's own document. The caller must supply a
  ``match`` function that returns True for the row's document; without it the
  mode refuses to run.

Why not "retrieve the best passage for the claim"?
-------------------------------------------------
Because the top hit for a claim can be a *different* article. Training on it
would keep the row's label while showing the model someone else's document -
silent label corruption, and exactly the kind of quiet error this project is
careful about elsewhere. Passage selection therefore never crosses documents.

The leakage rule
----------------
* ``best_chunk`` and ``chunks`` read only the row's own article: no retrieval,
  no labels, nothing from Development or Test.
* ``corpus_passage`` must use a Train-only corpus, so a Development article can
  never enter training. ``assert_train_only`` refuses any corpus whose
  partition is not ``train``, and the audit records ``selection_partition`` so
  the run manifest carries the proof.

Nothing here loads a model or a dataset; everything takes callables, so the
module is testable on a laptop (see ``test_passage_input.py``).
"""

from __future__ import annotations

import math
import re

__all__ = [
    "BEST_CHUNK",
    "CHUNKS",
    "CORPUS_PASSAGE",
    "WHOLE_ARTICLE",
    "assert_train_only",
    "claim_terms",
    "token_windows",
    "score_chunks",
    "best_chunk",
    "select_corpus_passage",
    "build_premises",
    "count_pair_tokens",
    "encode_rows",
    "audit_lengths",
    "build_training_inputs",
    "maxpool_prompt_scores",
]

WHOLE_ARTICLE = "whole_article"
BEST_CHUNK = "best_chunk"
CHUNKS = "chunks"
CORPUS_PASSAGE = "corpus_passage"

# The hypothesis format the repo already uses in full_data_encode_rows.
DEFAULT_HYPOTHESIS_TEMPLATE = "الادعاء: {claim}\n{prompt}"

DEFAULT_LIMITS = (128, 192, 256, 384, 512)
DEFAULT_WINDOW = 448
DEFAULT_STRIDE = 96

_ARABIC_MARKS = re.compile(r"[\u064B-\u0652\u0670\u0640]")
_WORD = re.compile(r"[^\W\d_]+", re.UNICODE)

# Arabic function words that carry no claim content; kept short and explicit so
# the selection rule stays readable and does not pretend to be a stemmer.
_STOPWORDS = frozenset(
    """في من على إلى عن أن إن كان كانت هذا هذه ذلك التي الذي و أو ثم قد لم لن ما لا
    هل مع بعد قبل بين كل بعض غير حيث كما أي أيها هو هي هم نحن أنا عند لدى""".split()
)


# --------------------------------------------------------------------------
# leakage guard
# --------------------------------------------------------------------------

def _partition_value(corpus):
    partition = getattr(corpus, "partition", None)
    if partition is None:
        return None
    return getattr(partition, "value", partition)


def assert_train_only(corpus):
    """Raise unless the corpus is the Train partition.

    Accepts the repo's ``Partition`` enum or a plain string and refuses
    anything it cannot prove is Train - including a corpus that exposes no
    partition at all, because then the guarantee is simply missing.
    """
    value = _partition_value(corpus)
    if value is None:
        raise ValueError(
            "corpus exposes no partition; Train-only selection cannot be proven, "
            "so corpus passages are refused"
        )
    if str(value).strip().casefold() != "train":
        raise ValueError(
            "corpus passages must come from a Train-only corpus, got partition=%r" % (value,)
        )
    return True


# --------------------------------------------------------------------------
# claim terms and chunk scoring
# --------------------------------------------------------------------------

def claim_terms(text):
    """Content words of a claim, normalised just enough to compare."""
    cleaned = _ARABIC_MARKS.sub("", str(text))
    terms = []
    for word in _WORD.findall(cleaned):
        lowered = word.casefold()
        if lowered in _STOPWORDS or len(lowered) < 2:
            continue
        terms.append(lowered)
    return terms


def token_windows(text, tokenize, detokenize, window=DEFAULT_WINDOW, stride=DEFAULT_STRIDE):
    """Split ``text`` into overlapping windows of at most ``window`` tokens.

    The text is tokenised once, sliced by token ids and decoded back, so a
    window is measured in real model tokens and the whole article costs one
    tokeniser call plus one per window. ``tokenize(text) -> list[int]`` and
    ``detokenize(ids) -> str`` are supplied by the caller (a Hugging Face
    tokenizer satisfies both).
    """
    if window <= 0:
        raise ValueError("window must be positive")
    if not 0 <= stride < window:
        raise ValueError("stride must be >= 0 and < window")
    ids = list(tokenize(str(text)))
    if not ids:
        return []
    windows = []
    start = 0
    while start < len(ids):
        end = min(start + window, len(ids))
        windows.append(detokenize(ids[start:end]))
        if end >= len(ids):
            break
        start = end - stride
    return windows


def score_chunks(chunks, claim):
    """Fraction of the claim's distinct content terms present in each chunk."""
    terms = set(claim_terms(claim))
    if not terms:
        return [0.0] * len(chunks)
    scores = []
    for chunk in chunks:
        present = terms & set(claim_terms(chunk))
        scores.append(len(present) / len(terms))
    return scores


def best_chunk(article, claim, tokenize, detokenize, window=DEFAULT_WINDOW, stride=DEFAULT_STRIDE):
    """The single window of ``article`` that covers most of the claim's terms.

    Ties go to the earliest window, so the choice is deterministic. The rule
    reads the claim and the article only - no labels, no other rows.
    """
    chunks = token_windows(article, tokenize, detokenize, window=window, stride=stride)
    if not chunks:
        return None, {"chunks": 0, "score": None}
    scores = score_chunks(chunks, claim)
    index = max(range(len(chunks)), key=lambda i: (scores[i], -i))
    return chunks[index], {"chunks": len(chunks), "score": round(scores[index], 4),
                           "chunk_index": index}


# --------------------------------------------------------------------------
# corpus passages (same document only)
# --------------------------------------------------------------------------

def select_corpus_passage(corpus, claim, retrieve_fn, row, match, top_k=10):
    """A corpus passage for ``claim`` that belongs to ``row``'s own document.

    ``retrieve_fn(corpus, claim, top_k) -> result`` with ``result.hits``, each
    hit exposing ``rank``, ``lexical_score`` and ``passages[0]`` whose ``.text``,
    ``.id`` and ``.document`` are read. ``match(hit.document, row) -> bool``
    decides ownership; the first hit it accepts is returned. If nothing
    matches, this returns None and the caller falls back to ``best_chunk``,
    which is recorded in the audit rather than passing silently.
    """
    assert_train_only(corpus)
    result = retrieve_fn(corpus, claim, top_k)
    hits = getattr(result, "hits", None)
    if hits is None:
        raise TypeError("retrieve_fn must return an object with .hits")
    for hit in hits[:top_k]:
        if not match(hit.document, row):
            continue
        passage = hit.passages[0]
        return {
            "text": passage.text,
            "document_id": passage.document.id,
            "passage_id": passage.id,
            "rank": hit.rank,
            "lexical_score": hit.lexical_score,
            "partition": _partition_value(corpus),
        }
    return None


# --------------------------------------------------------------------------
# premises and encodings
# --------------------------------------------------------------------------

def build_premises(row, *, mode=BEST_CHUNK, corpus=None, retrieve_fn=None, match=None,
                   top_k=10, tokenize=None, detokenize=None, window=DEFAULT_WINDOW,
                   stride=DEFAULT_STRIDE):
    """Return the premise list for one training row."""
    if mode == WHOLE_ARTICLE:
        return [{"premise": row["article"], "chunk_index": 0, "fallback": None}]

    if mode == BEST_CHUNK:
        if tokenize is None or detokenize is None:
            raise ValueError("best_chunk mode needs tokenize and detokenize")
        text, info = best_chunk(row["article"], row["claim"], tokenize, detokenize,
                                window=window, stride=stride)
        if text is None:
            return [{"premise": row["article"], "chunk_index": 0, "fallback": "EMPTY_ARTICLE"}]
        return [{"premise": text, "chunk_index": info["chunk_index"], "fallback": None,
                 "chunk_info": info}]

    if mode == CHUNKS:
        if tokenize is None or detokenize is None:
            raise ValueError("chunks mode needs tokenize and detokenize")
        pieces = token_windows(row["article"], tokenize, detokenize, window=window, stride=stride)
        if not pieces:
            return [{"premise": row["article"], "chunk_index": 0, "fallback": "EMPTY_ARTICLE"}]
        return [{"premise": piece, "chunk_index": index, "fallback": None}
                for index, piece in enumerate(pieces)]

    if mode == CORPUS_PASSAGE:
        if corpus is None or retrieve_fn is None or match is None:
            raise ValueError("corpus_passage mode needs a corpus, retrieve_fn and match")
        passage = select_corpus_passage(corpus, row["claim"], retrieve_fn, row, match, top_k=top_k)
        if passage is not None:
            return [{"premise": passage["text"], "chunk_index": 0, "fallback": None,
                     "passage_id": passage["passage_id"], "document_id": passage["document_id"]}]
        if tokenize is None or detokenize is None:
            raise ValueError("corpus_passage fallback needs tokenize and detokenize")
        text, info = best_chunk(row["article"], row["claim"], tokenize, detokenize,
                                window=window, stride=stride)
        return [{"premise": text if text is not None else row["article"],
                 "chunk_index": info.get("chunk_index", 0),
                 "fallback": "NO_CORPUS_PASSAGE_FOR_THIS_DOCUMENT"}]

    raise ValueError("unknown mode %r" % (mode,))


def count_pair_tokens(tokenizer, premise, hypothesis):
    """Untruncated token length of one (premise, hypothesis) pair.

    The tokenizer is called the way ``transformers`` is: a single pair comes
    back as a batch of one, so the row is ``input_ids[0]``.
    """
    encoded = tokenizer(premise, hypothesis, add_special_tokens=True,
                        truncation=False, padding=False)
    ids = encoded["input_ids"]
    row = ids[0] if ids and isinstance(ids[0], (list, tuple)) else ids
    return len(row)


def encode_rows(rows, tokenizer, prompts, *, mode=BEST_CHUNK, corpus=None, retrieve_fn=None,
                match=None, top_k=10, tokenize=None, detokenize=None,
                window=DEFAULT_WINDOW, stride=DEFAULT_STRIDE, max_length=512,
                hypothesis_template=DEFAULT_HYPOTHESIS_TEMPLATE):
    """Encode rows into the shape ``full_data_encode_rows`` returns.

    ``encoded_rows[i]`` is the list of prompt encodings for row ``i``: four
    entries per premise, in (premise, prompt) order. In ``best_chunk`` mode that
    is exactly four per row, so it drops into the existing training loop.
    """
    if not prompts:
        raise ValueError("prompts must not be empty")
    encoded_rows = []
    pair_lengths = []
    meta = []
    for row_index, row in enumerate(rows):
        premises = build_premises(
            row, mode=mode, corpus=corpus, retrieve_fn=retrieve_fn, match=match,
            top_k=top_k, tokenize=tokenize, detokenize=detokenize,
            window=window, stride=stride,
        )
        row_encodings = []
        for entry in premises:
            premise = entry["premise"]
            hypotheses = [hypothesis_template.format(claim=row["claim"], prompt=prompt)
                          for prompt in prompts]
            for hypothesis in hypotheses:
                pair_lengths.append(count_pair_tokens(tokenizer, premise, hypothesis))
            encoded = tokenizer([premise] * len(hypotheses), hypotheses, padding=False,
                                truncation="only_first", max_length=max_length,
                                return_attention_mask=True)
            keys = tuple(key for key in ("input_ids", "attention_mask", "token_type_ids")
                         if key in encoded)
            for prompt_index in range(len(hypotheses)):
                row_encodings.append({key: encoded[key][prompt_index] for key in keys})
        encoded_rows.append(row_encodings)
        meta.append(
            {
                "row_index": row_index,
                "source_row": row.get("source_row"),
                "mode": mode,
                "premises": [
                    {
                        "chunk_index": entry["chunk_index"],
                        "fallback": entry["fallback"],
                        "passage_id": entry.get("passage_id"),
                        "document_id": entry.get("document_id"),
                        "chunk_score": (entry.get("chunk_info") or {}).get("score"),
                        # premise length on its own (empty hypothesis), so the
                        # number is the premise plus the special tokens only
                        "premise_tokens": count_pair_tokens(tokenizer, entry["premise"], ""),
                    }
                    for entry in premises
                ],
                "encodings_per_row": len(row_encodings),
            }
        )
    return encoded_rows, {"rows": meta, "pair_lengths": pair_lengths}


# --------------------------------------------------------------------------
# audit - same keys as run_manifest.json so the two are comparable
# --------------------------------------------------------------------------

def _quantile(sorted_values, q):
    if not sorted_values:
        return None
    if len(sorted_values) == 1:
        return int(sorted_values[0])
    position = q * (len(sorted_values) - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return int(sorted_values[lower])
    weight = position - lower
    return int(round(sorted_values[lower] * (1 - weight) + sorted_values[upper] * weight))


def audit_lengths(pair_lengths, limits=DEFAULT_LIMITS):
    """Truncation rates and length quantiles, keyed like the run manifest."""
    values = sorted(int(value) for value in pair_lengths)
    total = len(values)
    if total == 0:
        raise ValueError("no pair lengths to audit")
    return {
        "pairs": total,
        "untruncated_pair_length_quantiles": {
            str(q): _quantile(values, q) for q in (0.50, 0.90, 0.95, 0.99, 1.0)
        },
        "truncation_rates_percent": {
            str(limit): round(100.0 * sum(1 for value in values if value > limit) / total, 3)
            for limit in limits
        },
        "mean_pair_length": round(sum(values) / total, 1),
    }


def build_training_inputs(rows, tokenizer, prompts, *, mode=BEST_CHUNK, corpus=None,
                          retrieve_fn=None, match=None, top_k=10, tokenize=None,
                          detokenize=None, window=DEFAULT_WINDOW, stride=DEFAULT_STRIDE,
                          max_length=512, limits=DEFAULT_LIMITS,
                          hypothesis_template=DEFAULT_HYPOTHESIS_TEMPLATE):
    """Encode and audit in one call; the audit is what goes into the run manifest."""
    encoded_rows, meta = encode_rows(
        rows, tokenizer, prompts, mode=mode, corpus=corpus, retrieve_fn=retrieve_fn,
        match=match, top_k=top_k, tokenize=tokenize, detokenize=detokenize,
        window=window, stride=stride, max_length=max_length,
        hypothesis_template=hypothesis_template,
    )
    audit = audit_lengths(meta["pair_lengths"], limits)
    partition = _partition_value(corpus) if corpus is not None else None
    audit.update(
        {
            "mode": mode,
            "max_length": max_length,
            "window": window,
            "stride": stride,
            "selection_partition": partition,
            "train_only_selection": (partition is not None
                                     and str(partition).casefold() == "train"),
            "rows": len(rows),
            "encodings_per_row": sorted({row["encodings_per_row"] for row in meta["rows"]}),
            "fallback_rows": sum(1 for row in meta["rows"]
                                 for premise in row["premises"]
                                 if premise["fallback"] is not None),
            "premise_tokens_p95": _quantile(
                sorted(premise["premise_tokens"] for row in meta["rows"]
                       for premise in row["premises"]), 0.95),
        }
    )
    return encoded_rows, audit, meta


# --------------------------------------------------------------------------
# chunk aggregation at evaluation
# --------------------------------------------------------------------------

def maxpool_prompt_scores(chunk_scores):
    """Max-pool per-prompt scores across the chunks of one row.

    ``chunk_scores`` is one entry per chunk, each a list of four scores in
    prompt order. Returns ``(pooled, winning_chunk_index_per_prompt)``. Max
    pooling is the same rule the repo already applies when it takes
    ``hit.passages[0]``; it is written here so the choice is explicit.
    """
    if not chunk_scores:
        raise ValueError("no chunk scores")
    width = len(chunk_scores[0])
    if any(len(row) != width for row in chunk_scores):
        raise ValueError("every chunk must score the same number of prompts")
    pooled = [max(row[index] for row in chunk_scores) for index in range(width)]
    winners = [max(range(len(chunk_scores)), key=lambda chunk: chunk_scores[chunk][index])
               for index in range(width)]
    return pooled, winners
