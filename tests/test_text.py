import unittest

from context_deduper.text import (
    containment,
    jaccard,
    normalize,
    shingles,
    word_count,
)


class NormalizeTests(unittest.TestCase):
    def test_lowercases_and_drops_punctuation(self):
        self.assertEqual(normalize("Refunds, Processed!"), ["refunds", "processed"])

    def test_keeps_digits(self):
        self.assertEqual(normalize("within 5 days"), ["within", "5", "days"])

    def test_empty(self):
        self.assertEqual(normalize("   "), [])
        self.assertEqual(normalize(".,!"), [])


class ShingleTests(unittest.TestCase):
    def test_count(self):
        text = "a b c d e f g"  # 7 tokens, size 5 -> 3 shingles
        self.assertEqual(len(shingles(text, 5)), 3)

    def test_short_text_is_one_shingle(self):
        self.assertEqual(shingles("a b", 5), frozenset({("a", "b")}))

    def test_empty_text(self):
        self.assertEqual(shingles("", 5), frozenset())

    def test_punctuation_ignored(self):
        self.assertEqual(shingles("a, b c d e", 5), shingles("a b c d e", 5))

    def test_bad_size(self):
        with self.assertRaises(ValueError):
            shingles("a b", 0)


class ScoreTests(unittest.TestCase):
    def test_jaccard_identical(self):
        s = shingles("one two three four five six")
        self.assertAlmostEqual(jaccard(s, s), 1.0)

    def test_jaccard_disjoint(self):
        a = shingles("alpha beta gamma delta epsilon")
        b = shingles("one two three four five")
        self.assertAlmostEqual(jaccard(a, b), 0.0)

    def test_jaccard_empty_sets(self):
        self.assertAlmostEqual(jaccard(frozenset(), frozenset()), 1.0)
        self.assertAlmostEqual(jaccard(frozenset(), frozenset({("a",)})), 0.0)

    def test_jaccard_symmetric(self):
        a = shingles("alpha beta gamma delta epsilon zeta")
        b = shingles("alpha beta gamma delta epsilon eta")
        self.assertAlmostEqual(jaccard(a, b), jaccard(b, a))

    def test_containment_of_subset(self):
        small = shingles("alpha beta gamma delta epsilon")
        large = shingles("alpha beta gamma delta epsilon zeta eta theta")
        self.assertAlmostEqual(containment(small, large), 1.0)
        self.assertLess(jaccard(small, large), 1.0)

    def test_containment_empty(self):
        self.assertAlmostEqual(containment(frozenset(), frozenset()), 1.0)
        self.assertAlmostEqual(containment(frozenset(), frozenset({("a",)})), 0.0)

    def test_word_count(self):
        self.assertEqual(word_count("one two  three"), 3)
        self.assertEqual(word_count(""), 0)


if __name__ == "__main__":
    unittest.main()



class ScriptTests(unittest.TestCase):
    """Words in scripts that use combining marks must stay whole."""

    def test_hindi_words_stay_whole(self):
        self.assertEqual(normalize("नमस्ते दुनिया"), ["नमस्ते", "दुनिया"])

    def test_telugu_words_stay_whole(self):
        self.assertEqual(normalize("నమస్కారం ప్రపంచం"), ["నమస్కారం", "ప్రపంచం"])

    def test_ascii_tokens_are_unchanged(self):
        self.assertEqual(normalize("Hello, world! a_b"), ["hello", "world", "a", "b"])
