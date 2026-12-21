import unittest

from token_embeddings import (
    add_vectors,
    embedding_lookups,
    get_input_embeddings,
    initialize_embeddings,
)


class TokenEmbeddingTests(unittest.TestCase):
    def test_initialization_creates_independent_rows_within_bounds(self):
        matrix = initialize_embeddings(vocab_size=3, embedding_dim=2)

        self.assertEqual(len(matrix), 3)
        for row in matrix:
            self.assertEqual(len(row), 2)
            for value in row:
                self.assertGreaterEqual(value, -0.1)
                self.assertLessEqual(value, 0.1)

        matrix[0][0] = 1
        self.assertNotEqual(matrix[1][0], 1)
        self.assertNotEqual(matrix[2][0], 1)

    def test_lookup_preserves_order_and_repeated_ids(self):
        matrix = [[1, 2], [3, 4], [5, 6]]
        self.assertEqual(embedding_lookups([2, 0, 2], matrix), [[5, 6], [1, 2], [5, 6]])

    def test_add_vectors_combines_matching_coordinates(self):
        self.assertEqual(add_vectors([2, -3, 0], [-4, 3, 1]), [-2, 0, 1])

    def test_add_vectors_rejects_mismatched_dimensions(self):
        with self.assertRaises(ValueError):
            add_vectors([1], [2, 3])

    def test_input_embeddings_use_the_position_of_each_occurrence(self):
        tokens = [[10, 20], [30, 40]]
        positions = [[1, 0], [0, 2], [-1, 3]]

        result = get_input_embeddings([1, 0, 1], tokens, positions)

        self.assertEqual(result, [[31, 40], [10, 22], [29, 43]])
        self.assertEqual(tokens, [[10, 20], [30, 40]])
        self.assertEqual(positions, [[1, 0], [0, 2], [-1, 3]])

    def test_empty_sequence_has_no_input_embeddings(self):
        self.assertEqual(get_input_embeddings([], [[1, 2]], [[3, 4]]), [])

    def test_input_embeddings_require_a_position_for_every_token(self):
        with self.assertRaises(IndexError):
            get_input_embeddings([0, 0], [[1, 2]], [[3, 4]])
