import unittest

from context_deduper.dedupe import DedupeResult, DroppedChunk, dedupe, pairwise_overlaps

SMALL = "alpha beta gamma delta epsilon"
LARGE = "alpha beta gamma delta epsilon zeta eta theta iota kappa"
OTHER = "one two three four five six seven"


class BasicTests(unittest.TestCase):
    def test_empty_input(self):
        result = dedupe([])
        self.assertEqual(result.kept, [])
        self.assertEqual(result.kept_indices, [])
        report = result.report()
        self.assertEqual(report["chunks_in"], 0)
        self.assertEqual(report["saved_fraction"], 0.0)

    def test_exact_duplicate_dropped(self):
        result = dedupe([SMALL, SMALL])
        self.assertEqual(result.kept, [SMALL])
        self.assertEqual(result.kept_indices, [0])
        self.assertEqual(len(result.dropped), 1)
        self.assertEqual(result.dropped[0].index, 1)
        self.assertEqual(result.dropped[0].matched_index, 0)
        self.assertAlmostEqual(result.dropped[0].score, 1.0)

    def test_distinct_chunks_all_kept(self):
        result = dedupe([SMALL, OTHER])
        self.assertEqual(result.kept_indices, [0, 1])
        self.assertEqual(result.dropped, [])

    def test_original_order_preserved(self):
        chunks = [OTHER, SMALL, OTHER + " eight", SMALL]
        result = dedupe(chunks)
        self.assertEqual(result.kept_indices, sorted(result.kept_indices))
        self.assertEqual(result.kept[0], OTHER)

    def test_empty_chunks_dropped(self):
        result = dedupe(["", "   ", SMALL])
        self.assertEqual(result.kept, [SMALL])
        reasons = {item.index: item.reason for item in result.dropped}
        self.assertEqual(reasons[0], "empty")
        self.assertEqual(reasons[1], "empty")
        self.assertIsNone(result.dropped[0].matched_index)


class ThresholdTests(unittest.TestCase):
    PARAPHRASE = "alpha beta gamma delta epsilon zeta eta theta"  # shares 3 of 8 shingles? see below
    BASE = "alpha beta gamma delta epsilon zeta eta theta iota kappa"

    def test_threshold_controls_dropping(self):
        near = "alpha beta gamma delta epsilon zeta eta theta iota lambda"
        strict = dedupe([self.BASE, near], threshold=0.95)
        loose = dedupe([self.BASE, near], threshold=0.5)
        self.assertEqual(len(strict.dropped), 0)
        self.assertEqual(len(loose.dropped), 1)

    def test_threshold_zero_drops_anything_sharing_a_shingle(self):
        shares = "alpha beta gamma delta epsilon zeta eta theta"
        disjoint = "one two three four five six seven"
        result = dedupe([SMALL, shares, disjoint], threshold=0.0)
        self.assertEqual(result.kept_indices, [0, 2])
        self.assertEqual(result.dropped[0].index, 1)

    def test_out_of_range_threshold(self):
        with self.assertRaises(ValueError):
            dedupe([SMALL], threshold=1.5)
        with self.assertRaises(ValueError):
            dedupe([SMALL], threshold=-0.1)


class ModeTests(unittest.TestCase):
    def test_containment_catches_copied_substring(self):
        copy = "alpha beta gamma delta epsilon"
        jac = dedupe([LARGE, copy], threshold=0.8, mode="jaccard")
        con = dedupe([LARGE, copy], threshold=0.8, mode="containment")
        self.assertEqual(len(jac.dropped), 0)   # size difference keeps jaccard low
        self.assertEqual(len(con.dropped), 1)   # containment sees the copy
        self.assertEqual(con.dropped[0].index, 1)

    def test_bad_mode(self):
        with self.assertRaises(ValueError):
            dedupe([SMALL], mode="cosine")


class KeepTests(unittest.TestCase):
    def test_first_wins_by_default(self):
        result = dedupe([SMALL, LARGE], threshold=0.9, mode="containment")
        self.assertEqual(result.kept, [SMALL])
        self.assertEqual(result.dropped[0].index, 1)

    def test_longest_wins_when_asked(self):
        result = dedupe([SMALL, LARGE], threshold=0.9, mode="containment", keep="longest")
        self.assertEqual(result.kept, [LARGE])
        self.assertEqual(result.kept_indices, [1])
        self.assertEqual(result.dropped[0].index, 0)
        self.assertEqual(result.dropped[0].matched_index, 1)

    def test_bad_keep_mode(self):
        with self.assertRaises(ValueError):
            dedupe([SMALL], keep="newest")


class ReportTests(unittest.TestCase):
    def test_counts_and_words(self):
        result = dedupe(["one two three four five", "one two three four five"])
        report = result.report()
        self.assertEqual(report["chunks_in"], 2)
        self.assertEqual(report["chunks_out"], 1)
        self.assertEqual(report["dropped"], 1)
        self.assertEqual(report["words_in"], 10)
        self.assertEqual(report["words_out"], 5)
        self.assertEqual(report["words_saved"], 5)
        self.assertAlmostEqual(report["saved_fraction"], 0.5)
        self.assertEqual(report["mode"], "jaccard")
        self.assertEqual(report["keep"], "first")

    def test_report_fields_present(self):
        report = dedupe([SMALL]).report()
        for key in ("chunks_in", "chunks_out", "dropped", "words_in", "words_out",
                    "words_saved", "saved_fraction", "threshold", "mode", "keep",
                    "shingle_size"):
            self.assertIn(key, report)

    def test_dropped_to_dict(self):
        result = dedupe([SMALL, SMALL])
        data = result.dropped[0].to_dict()
        self.assertEqual(data["index"], 1)
        self.assertEqual(data["matched_index"], 0)
        self.assertIn("near-duplicate", data["reason"])


class InputValidationTests(unittest.TestCase):
    def test_non_string_chunk(self):
        with self.assertRaises(TypeError):
            dedupe([SMALL, 42])

    def test_bad_shingle_size(self):
        with self.assertRaises(ValueError):
            dedupe([SMALL], shingle_size=0)


class PairwiseTests(unittest.TestCase):
    def test_pairs_sorted_desc(self):
        pairs = pairwise_overlaps([SMALL, SMALL, OTHER])
        self.assertTrue(pairs)
        scores = [pair["jaccard"] for pair in pairs]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertEqual(pairs[0], {"a": 0, "b": 1, "jaccard": 1.0})

    def test_no_pairs_for_disjoint(self):
        self.assertEqual(pairwise_overlaps([SMALL, OTHER]), [])


if __name__ == "__main__":
    unittest.main()



class WordCountTests(unittest.TestCase):
    def test_dropped_chunk_carries_its_word_count(self):
        result = dedupe(["one two three four five", "one two three four five"])
        [dropped] = result.dropped
        self.assertEqual(dropped.words, 5)
        self.assertEqual(dropped.to_dict()["words"], 5)

    def test_empty_chunk_counts_zero_words(self):
        result = dedupe(["", "one two three"])
        empty = next(item for item in result.dropped if item.reason == "empty")
        self.assertEqual(empty.words, 0)

    def test_report_from_a_directly_built_result(self):
        # The public dataclasses can be built without dedupe(); the numbers must
        # still add up rather than reporting zero words saved.
        result = DedupeResult(
            kept=["alpha beta gamma delta epsilon"],
            kept_indices=[0],
            dropped=[DroppedChunk(1, "near-duplicate of chunk 0", 1.0, 0, 5)],
        )
        report = result.report()
        self.assertEqual(report["chunks_in"], 2)
        self.assertEqual(report["words_in"], 10)
        self.assertEqual(report["words_saved"], 5)
        self.assertAlmostEqual(report["saved_fraction"], 0.5)



class NonLatinTests(unittest.TestCase):
    HINDI = "नमस्ते दुनिया यह एक परीक्षण है"
    TELUGU = "నమస్కారం ప్రపంచం ఇది ఒక పరీక్ష"

    def test_hindi_chunk_is_not_dropped_as_empty(self):
        result = dedupe([self.HINDI, "one two three four five six"])
        self.assertEqual(result.kept_indices, [0, 1])
        self.assertEqual(result.dropped, [])

    def test_identical_hindi_chunks_are_deduped(self):
        result = dedupe([self.HINDI, self.HINDI])
        self.assertEqual(result.kept_indices, [0])
        self.assertEqual(result.dropped[0].index, 1)

    def test_telugu_and_hindi_chunks_are_kept_apart(self):
        result = dedupe([self.HINDI, self.TELUGU])
        self.assertEqual(result.kept_indices, [0, 1])


class HindiDeletionRegressionTests(unittest.TestCase):
    """The exact input that used to delete every Hindi chunk as 'empty'."""

    HINDI = "नमस्ते दुनिया यह एक परीक्षण है"

    def test_two_hindi_chunks_and_one_english_chunk(self):
        result = dedupe([self.HINDI, self.HINDI, "hello world this is a test"])
        self.assertEqual(result.kept_indices, [0, 2])
        self.assertEqual([d.index for d in result.dropped], [1])
        self.assertNotIn("empty", [d.reason for d in result.dropped])

    def test_no_chunk_is_ever_dropped_as_empty_for_hindi_text(self):
        result = dedupe([self.HINDI, "नमस्ते दुनिया यह एक अलग वाक्य है"])
        self.assertEqual(result.dropped, [])
