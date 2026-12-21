import unittest

from byte_bpe import bpe, encode, get_pair_frequencies, merge_tokens


class ByteBPETests(unittest.TestCase):
    def setUp(self):
        # Training extends the vocabulary in place. Start each test with raw bytes.
        self.vocabulary = {i: bytes([i]) for i in range(256)}

    def test_pair_counts_include_overlapping_occurrences(self):
        self.assertEqual(
            get_pair_frequencies([1, 1, 1, 2, 1]),
            {(1, 1): 2, (1, 2): 1, (2, 1): 1},
        )

    def test_merging_consumes_each_token_at_most_once_from_the_left(self):
        self.assertEqual(
            merge_tokens([1, 1, 1, 2, 1, 1], (1, 1), 256),
            [256, 1, 2, 256],
        )

    def test_training_recounts_pairs_and_builds_composite_tokens(self):
        # The most frequent pair "ab" occurs three times, then "abc" twice.
        tokens, merges = bpe(b"xabcabcab", self.vocabulary, num_merges=2)

        self.assertEqual(merges, [(ord("a"), ord("b")), (256, ord("c"))])
        self.assertEqual(tokens, [ord("x"), 257, 257, 256])
        self.assertEqual(self.vocabulary[256], b"ab")
        self.assertEqual(self.vocabulary[257], b"abc")

    def test_training_stops_when_no_pairs_remain(self):
        tokens, merges = bpe(b"aaaa", self.vocabulary, num_merges=10)
        self.assertEqual(tokens, [257])
        self.assertEqual(merges, [(97, 97), (256, 256)])
        self.assertEqual(self.vocabulary[257], b"aaaa")

    def test_empty_and_single_byte_inputs_need_no_merges(self):
        for data in (b"", b"x"):
            with self.subTest(data=data):
                tokens, merges = bpe(data, self.vocabulary)
                self.assertEqual(list(tokens), list(data))
                self.assertEqual(merges, [])
                self.assertEqual(len(self.vocabulary), 256)

    def test_encoding_replays_rules_in_training_order_on_new_text(self):
        merges = [(ord("a"), ord("b")), (256, ord("c"))]
        self.assertEqual(encode("abc!ab", merges), [257, ord("!"), 256])
        self.assertEqual(encode("", merges), [])

    def test_encoding_preserves_utf8_bytes_including_unseen_characters(self):
        _, merges = bpe("éé".encode("utf-8"), self.vocabulary, num_merges=1)
        text = "é 🌍\n"
        ids = encode(text, merges)

        self.assertEqual(ids, [256, *" 🌍\n".encode("utf-8")])
        self.assertEqual(b"".join(self.vocabulary[i] for i in ids).decode("utf-8"), text)
