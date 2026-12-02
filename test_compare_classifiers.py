import unittest

from compare_classifiers import choose_threshold, clean_training, match_scores, measure


class ComparisonTests(unittest.TestCase):
    def test_selects_best_validation_recall_within_false_positive_limit(self):
        scores = [0.9, 0.8, 0.75, 0.7, 0.7, 0.1]
        labels = [1, 0, 1, 1, 0, 0]
        self.assertEqual(choose_threshold(scores, labels, 1 / 3), 0.75)
        self.assertEqual(measure(scores, labels, 0.75)["aiDetected"], 2)

    def test_ties_cannot_be_split_to_meet_the_budget(self):
        scores, labels = [0.8, 0.8, 0.7, 0.6], [1, 0, 1, 0]
        threshold = choose_threshold(scores, labels, 0)
        self.assertIsNone(threshold)
        self.assertIsNone(measure(scores, labels, threshold)["aiPrecision"])

    def test_prefers_lower_false_positives_then_stricter_threshold(self):
        self.assertEqual(choose_threshold([0.9, 0.8, 0.7, 0.6], [1, 1, 0, 0], 0.5), 0.8)

    def test_test_measurement_does_not_retune_on_test_labels(self):
        threshold = choose_threshold([0.9, 0.8, 0.7, 0.6], [1, 0, 1, 0], 0)
        result = measure([0.99, 0.98, 0.8, 0.7], [0, 0, 1, 1], threshold)
        self.assertEqual(threshold, 0.9)
        self.assertEqual(result["aiRecall"], 0)
        self.assertEqual(result["humanFalsePositiveRate"], 1)

    def test_report_aligns_labels_and_scores_to_original_dataset_rows(self):
        tweets = [{"text": "first", "label": 0}, {"text": "second", "label": 1}]
        report = {"perClass": 1, "results": [
            {"row": 2, "gold": "ai", "aiScore": 0.6}, {"row": 1, "gold": "human", "aiScore": 0.4},
        ]}
        self.assertEqual(match_scores(report, tweets), [(2, "second", 1, 0.6), (1, "first", 0, 0.4)])
        report["results"][0]["gold"] = "human"
        with self.assertRaisesRegex(ValueError, "label does not match"):
            match_scores(report, tweets)

    def test_excludes_normalized_duplicates_from_training(self):
        train = [{"text": "Hello    WORLD", "label": 0}, {"text": "keep me", "label": 1}]
        validation = [{"text": "hello world", "label": 1}]
        test = [{"text": "test only", "label": 0}]
        self.assertEqual(clean_training(train, validation, test), train[1:])
        with self.assertRaisesRegex(ValueError, "overlapping tweet text"):
            clean_training(train, validation, validation)


if __name__ == "__main__":
    unittest.main()
