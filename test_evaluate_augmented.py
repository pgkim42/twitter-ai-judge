import unittest

from evaluate_augmented import human_summary, sample_sentiment


class AugmentationTests(unittest.TestCase):
    def test_excludes_old_authors_and_normalized_text_across_new_splits(self):
        candidates = [
            {"author": "already-seen", "text": "different text"},
            {"author": "b", "text": "Old   POST"},
            {"author": "c", "text": "first distinct post"},
            {"author": "c", "text": "another post by c"},
            {"author": "d", "text": "First distinct post"},
            {"author": "e", "text": "second distinct post"},
        ]
        authors, texts = {"already-seen"}, {"old post"}
        self.assertEqual(sample_sentiment(candidates, 1, authors, texts), [candidates[2]])
        self.assertEqual(sample_sentiment(candidates, 1, authors, texts), [candidates[5]])
        self.assertEqual(authors, {"already-seen", "c", "e"})

    def test_badge_summary_uses_inclusive_threshold_and_keeps_no_badge_policy(self):
        self.assertEqual(human_summary([0.4, 0.5, 0.7], 0.5),
                         {"humanTotal": 3, "humanFlagged": 2, "humanFalsePositiveRate": 2 / 3})
        self.assertEqual(human_summary([0.9, 1.0], None)["humanFlagged"], 0)


if __name__ == "__main__":
    unittest.main()
