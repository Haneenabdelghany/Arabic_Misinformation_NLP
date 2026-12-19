"""Unit tests for passage_input.py - no GPU, no data, no network.

Run:  python -m unittest test_passage_input -v
"""

import unittest

import passage_input as pi


class FakePartition:
    def __init__(self, value):
        self.value = value


class FakeCorpus:
    def __init__(self, partition):
        self.partition = FakePartition(partition)


class FakePassage:
    def __init__(self, text, passage_id="p1", document_id="doc-own"):
        self.text = text
        self.id = passage_id
        self.document = type("Doc", (), {"id": document_id})()


class FakeHit:
    def __init__(self, rank, score, passage):
        self.rank = rank
        self.lexical_score = score
        self.passages = [passage]
        self.document = passage.document  # matches RetrievalHit.document


class FakeResult:
    def __init__(self, hits):
        self.hits = hits


def retrieve_fn(corpus, claim, top_k):
    return FakeResult([FakeHit(1, 0.51, FakePassage("مقطع من مقال آخر تماما", "p-other", "doc-other"))])


def retrieve_own(corpus, claim, top_k):
    return FakeResult([
        FakeHit(1, 0.9, FakePassage("مقطع من مقال مختلف", "p-other", "doc-other")),
        FakeHit(2, 0.6, FakePassage("المقطع الصحيح من نفس المقال", "p-own", "doc-own")),
    ])


def match_own(document, row):
    return document.id == row.get("document_id")


class WordTokenizer:
    """One token per whitespace word plus 3 special tokens - HF-like output."""

    def __call__(self, premises, hypotheses, add_special_tokens=True, truncation=False,
                 padding=False, max_length=None, return_attention_mask=True):
        if isinstance(premises, str):
            premises, hypotheses = [premises], [hypotheses]
        ids = []
        for premise, hypothesis in zip(premises, hypotheses):
            length = len(premise.split()) + len(hypothesis.split()) + (3 if add_special_tokens else 0)
            if truncation == "only_first" and max_length:
                length = min(length, max_length)
            ids.append(list(range(length)))
        out = {"input_ids": ids}
        if return_attention_mask:
            out["attention_mask"] = [[1] * len(row) for row in ids]
        return out


def count_tokens(text):
    return len(text.split())


def tokenize_words(text):
    return text.split()


def detokenize_words(ids):
    return " ".join(ids)


LONG_ARTICLE = " ".join("كلمة%d" % i for i in range(2000))
LONG_ARTICLE_WITH_CLAIM = " ".join("حشو%d" % i for i in range(900)) + " " + \
    "البنك المركزي يرفع أسعار الفائدة في مصر اليوم" + " " + \
    " ".join("حشو%d" % i for i in range(900))
PROMPTS = ["الوثيقة توافق على الادعاء.", "الوثيقة تتعارض مع الادعاء.",
           "الوثيقة تناقش الموضوع دون موقف.", "الوثيقة غير متعلقة بالادعاء."]
CLAIM = "البنك المركزي يرفع أسعار الفائدة في مصر"


class TestLeakageGuard(unittest.TestCase):
    def test_train_partition_is_accepted(self):
        self.assertTrue(pi.assert_train_only(FakeCorpus("train")))
        self.assertTrue(pi.assert_train_only(FakeCorpus("TRAIN")))

    def test_other_partitions_are_refused(self):
        for partition in ("validation", "test"):
            with self.assertRaises(ValueError):
                pi.assert_train_only(FakeCorpus(partition))

    def test_corpus_without_partition_is_refused(self):
        with self.assertRaises(ValueError):
            pi.assert_train_only(object())

    def test_corpus_passage_refuses_a_validation_corpus(self):
        row = {"claim": CLAIM, "article": LONG_ARTICLE, "document_id": "doc-own"}
        with self.assertRaises(ValueError):
            pi.select_corpus_passage(FakeCorpus("validation"), CLAIM, retrieve_fn, row,
                                     match_own)


class TestSameDocumentRule(unittest.TestCase):
    def test_a_passage_from_another_document_is_not_used(self):
        row = {"claim": CLAIM, "article": LONG_ARTICLE, "document_id": "doc-own"}
        picked = pi.select_corpus_passage(FakeCorpus("train"), CLAIM, retrieve_fn, row, match_own)
        self.assertIsNone(picked)  # the only hit belongs to another document

    def test_the_first_matching_passage_wins(self):
        row = {"claim": CLAIM, "article": LONG_ARTICLE, "document_id": "doc-own"}
        picked = pi.select_corpus_passage(FakeCorpus("train"), CLAIM, retrieve_own, row, match_own)
        self.assertEqual(picked["passage_id"], "p-own")
        self.assertEqual(picked["partition"], "train")

    def test_corpus_mode_falls_back_to_the_rows_own_article_and_says_so(self):
        row = {"claim": CLAIM, "article": LONG_ARTICLE, "document_id": "doc-own",
               "source_row": "train:7"}
        _, audit, meta = pi.build_training_inputs(
            [row], WordTokenizer(), PROMPTS, mode=pi.CORPUS_PASSAGE,
            corpus=FakeCorpus("train"), retrieve_fn=retrieve_fn, match=match_own,
            tokenize=tokenize_words, detokenize=detokenize_words, max_length=512,
        )
        self.assertEqual(audit["fallback_rows"], 1)
        self.assertEqual(meta["rows"][0]["premises"][0]["fallback"],
                         "NO_CORPUS_PASSAGE_FOR_THIS_DOCUMENT")


class TestChunking(unittest.TestCase):
    def test_windows_cover_the_text_and_respect_the_window(self):
        text = " ".join("t%d" % i for i in range(100))
        chunks = pi.token_windows(text, tokenize_words, detokenize_words, window=20, stride=5)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk.split()) <= 20 for chunk in chunks))
        self.assertEqual(chunks[0].split()[0], "t0")
        self.assertEqual(chunks[-1].split()[-1], "t99")
        self.assertEqual(chunks[0].split()[-5:], chunks[1].split()[:5])

    def test_invalid_windows_are_refused(self):
        with self.assertRaises(ValueError):
            pi.token_windows("a b c", tokenize_words, detokenize_words, window=0)
        with self.assertRaises(ValueError):
            pi.token_windows("a b c", tokenize_words, detokenize_words, window=10, stride=10)

    def test_empty_text_gives_no_windows(self):
        self.assertEqual(pi.token_windows("   ", tokenize_words, detokenize_words), [])

    def test_one_tokeniser_call_per_text_plus_one_per_window(self):
        calls = {"tokenize": 0}
        def counting_tokenize(text):
            calls["tokenize"] += 1
            return text.split()
        def counting_detokenize(ids):
            return " ".join(ids)
        pi.token_windows(" ".join("w%d" % i for i in range(1000)), counting_tokenize,
                         counting_detokenize, window=448, stride=96)
        self.assertEqual(calls["tokenize"], 1)


class TestBestChunk(unittest.TestCase):
    def test_the_chunk_holding_the_claim_is_chosen(self):
        text, info = pi.best_chunk(LONG_ARTICLE_WITH_CLAIM, CLAIM, tokenize_words,
                                   detokenize_words, window=200, stride=50)
        self.assertIn("البنك المركزي", text)
        self.assertGreater(info["score"], 0.5)
        self.assertGreater(info["chunks"], 1)

    def test_claim_terms_drop_stopwords_and_diacritics(self):
        terms = pi.claim_terms("في البنكِ المركزي")
        self.assertNotIn("في", terms)
        self.assertIn("البنك", terms)

    def test_ties_go_to_the_earliest_window(self):
        text = " ".join("x%d" % i for i in range(40))
        first, info = pi.best_chunk(text, "nothingmatches", tokenize_words, detokenize_words,
                                    window=10, stride=5)
        self.assertEqual(info["chunk_index"], 0)
        self.assertEqual(first.split()[0], "x0")

    def test_empty_article_is_reported(self):
        text, info = pi.best_chunk("   ", CLAIM, tokenize_words, detokenize_words)
        self.assertIsNone(text)
        self.assertEqual(info["chunks"], 0)


class TestTruncationFix(unittest.TestCase):
    def test_whole_article_mode_is_fully_truncated_at_256(self):
        row = {"claim": CLAIM, "article": LONG_ARTICLE, "source_row": "train:2"}
        encoded, audit, _ = pi.build_training_inputs(
            [row], WordTokenizer(), PROMPTS, mode=pi.WHOLE_ARTICLE, max_length=256,
        )
        self.assertEqual(len(encoded[0]), 4)
        self.assertEqual(audit["truncation_rates_percent"]["256"], 100.0)

    def test_best_chunk_removes_truncation_at_512(self):
        row = {"claim": CLAIM, "article": LONG_ARTICLE, "source_row": "train:2"}
        encoded, audit, meta = pi.build_training_inputs(
            [row], WordTokenizer(), PROMPTS, mode=pi.BEST_CHUNK,
            tokenize=tokenize_words, detokenize=detokenize_words, window=448, stride=96, max_length=512,
        )
        self.assertEqual(len(encoded[0]), 4)          # trainer contract preserved
        self.assertEqual(audit["truncation_rates_percent"]["512"], 0.0)
        self.assertEqual(audit["fallback_rows"], 0)
        # premise + the 3 special tokens the fake tokenizer adds
        self.assertLessEqual(audit["premise_tokens_p95"], 448 + 3)
        self.assertEqual(meta["rows"][0]["premises"][0]["fallback"], None)

    def test_chunks_mode_encodes_every_window(self):
        row = {"claim": CLAIM, "article": LONG_ARTICLE, "source_row": "train:4"}
        encoded, audit, meta = pi.build_training_inputs(
            [row], WordTokenizer(), PROMPTS, mode=pi.CHUNKS, tokenize=tokenize_words, detokenize=detokenize_words,
            window=448, stride=96, max_length=512,
        )
        per_row = len(encoded[0])
        self.assertEqual(per_row % 4, 0)
        self.assertGreater(per_row, 4)
        self.assertEqual(audit["truncation_rates_percent"]["512"], 0.0)
        self.assertEqual(meta["rows"][0]["encodings_per_row"], per_row)

    def test_audit_reports_that_no_corpus_was_used(self):
        row = {"claim": CLAIM, "article": LONG_ARTICLE, "source_row": "train:5"}
        _, audit, _ = pi.build_training_inputs(
            [row], WordTokenizer(), PROMPTS, mode=pi.BEST_CHUNK,
            tokenize=tokenize_words, detokenize=detokenize_words, max_length=512,
        )
        self.assertIsNone(audit["selection_partition"])
        self.assertFalse(audit["train_only_selection"])


class TestAudit(unittest.TestCase):
    def test_audit_matches_the_manifest_key_shape(self):
        audit = pi.audit_lengths([100, 200, 300, 400, 500])
        self.assertEqual(set(audit["untruncated_pair_length_quantiles"]),
                         {"0.5", "0.9", "0.95", "0.99", "1.0"})
        self.assertEqual(set(audit["truncation_rates_percent"]),
                         {"128", "192", "256", "384", "512"})
        self.assertEqual(audit["truncation_rates_percent"]["256"], 60.0)
        self.assertEqual(audit["truncation_rates_percent"]["512"], 0.0)
        self.assertEqual(audit["untruncated_pair_length_quantiles"]["1.0"], 500)

    def test_quantiles_on_a_known_series(self):
        audit = pi.audit_lengths(list(range(1, 101)))
        self.assertEqual(audit["untruncated_pair_length_quantiles"]["0.5"], 50)
        self.assertEqual(audit["untruncated_pair_length_quantiles"]["1.0"], 100)

    def test_empty_audit_is_refused(self):
        with self.assertRaises(ValueError):
            pi.audit_lengths([])


class TestMaxPool(unittest.TestCase):
    def test_pool_takes_the_max_per_prompt_and_names_the_chunk(self):
        pooled, winners = pi.maxpool_prompt_scores(
            [[0.1, 0.2, 0.3, 0.4], [0.9, 0.05, 0.05, 0.0], [0.0, 0.8, 0.1, 0.1]]
        )
        self.assertEqual(pooled, [0.9, 0.8, 0.3, 0.4])
        self.assertEqual(winners, [1, 2, 0, 0])

    def test_ragged_input_is_refused(self):
        with self.assertRaises(ValueError):
            pi.maxpool_prompt_scores([[0.1, 0.2], [0.1]])


if __name__ == "__main__":
    unittest.main(verbosity=2)
