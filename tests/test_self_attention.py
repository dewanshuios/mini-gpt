import math
import unittest

from self_attention import attention_scores, context_vector, dot, softmax, weighted_sums


class VectorTests(unittest.TestCase):
    def test_weighted_sum_accumulates_all_rows_by_coordinate(self):
        vectors = [[2, 4], [6, -2], [4, 8]]
        self.assertEqual(weighted_sums(vectors, [0.25, 0.25, 0.5]), [4, 4.5])

    def test_weighted_sum_rejects_empty_input(self):
        with self.assertRaises(ValueError):
            weighted_sums([], [])

    def test_weighted_sum_requires_one_weight_per_vector(self):
        for weights in ([1], [1, 2, 3]):
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                weighted_sums([[1], [2]], weights)

    def test_weighted_sum_rejects_inconsistent_dimensions(self):
        with self.assertRaises(ValueError):
            weighted_sums([[1, 2], [3]], [0.5, 0.5])

    def test_dot_sums_products_of_matching_coordinates(self):
        self.assertEqual(dot([1, 0, -2], [3, 5, 4]), -5)
        self.assertEqual(dot([0.5, 1.5], [2, 3]), 5.5)
        self.assertEqual(dot([], []), 0)

    def test_dot_rejects_mismatched_dimensions_in_either_order(self):
        for a, b in (([1], [2, 3]), ([1, 2], [3])):
            with self.subTest(a=a, b=b), self.assertRaises(ValueError):
                dot(a, b)


class AttentionTests(unittest.TestCase):
    def test_scores_include_the_target_and_only_its_predecessors(self):
        embeddings = [[2, 3], [-1, 4], [1, 2], [100, 100]]
        self.assertEqual(attention_scores(embeddings, 2), [8, 7, 5])

    def test_scores_reject_empty_embeddings(self):
        with self.assertRaises(ValueError):
            attention_scores([], 0)

    def test_scores_reject_indices_outside_the_sequence(self):
        for index in (-1, 2):
            with self.subTest(index=index), self.assertRaises(ValueError):
                attention_scores([[1], [2]], index)

    def test_softmax_normalizes_large_positive_and_negative_scores(self):
        # A score difference of log(3) gives a probability ratio of 3 to 1.
        for offset in (1000, -1000):
            with self.subTest(offset=offset):
                low, high = softmax([offset, offset + math.log(3)])
                self.assertAlmostEqual(low, 0.25)
                self.assertAlmostEqual(high, 0.75)

    def test_softmax_distributes_weight_evenly_for_equal_scores(self):
        self.assertEqual(softmax([2, 2, 2, 2]), [0.25] * 4)

    def test_softmax_rejects_empty_scores(self):
        with self.assertRaises(ValueError):
            softmax([])

    def test_first_token_has_only_its_own_embedding_as_context(self):
        self.assertEqual(context_vector([[3, -2], [4, 5]], 0), [3, -2])

    def test_context_uses_normalized_scores_and_ignores_future_tokens(self):
        # For target [1, 0], the scores are 0 and 1, so the weights are 1:e.
        prefix = [[0, 1], [1, 0]]
        result = context_vector(prefix, 1)
        self.assertAlmostEqual(result[0], math.e / (1 + math.e))
        self.assertAlmostEqual(result[1], 1 / (1 + math.e))
        self.assertEqual(context_vector(prefix + [[100, -100]], 1), result)
