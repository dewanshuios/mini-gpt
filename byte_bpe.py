# -------------------------------------------------------------------------------------
# ******** Byte Pair Encoding Intuition ***********
# We start with all 256 possible byte values in our vocabulary.
# Each token ID from 0 to 255 maps to a single byte, such as 100 -> b'd'.
#
# UTF-8 represents each Unicode code point using one to four bytes.
# A single byte may be only part of a character. For example, the bytes
# 195 and 169 together represent the letter e with an acute accent.
#
# We encode the training text as UTF-8. Initially, each byte is one token,
# and its byte value is also its token ID.
#
# We count adjacent token pairs and give the most frequent pair a new ID.
# In vocabulary, we map that ID to the two tokens' bytes joined in order.
# In merges, we map the pair of token IDs to the new ID.
# We replace each non-overlapping occurrence of the pair from left to right.
#
# We count pairs again because merging changes which tokens are neighbours.
# We repeat until we reach num_merges or there are no pairs left.
#
# Each merge reduces the token count while preserving the original bytes.
# To decode, we join all the tokens' bytes before decoding the result as UTF-8.
# The IDs were assigned based on how we constructed our vocabulary. They carry no inherent measure of semantic similarity. 
# Think of them as student roll numbers.
# A student with roll number 80 isn't twice as intelligent as a student with roll number 40.
# We need a representation that allows our model to learn relationships between tokens.
# -------------------------------------------------------------------------------------

vocabulary = {}
training_text = "Hello My name is Dewanshu Sharma. I was born and brought up in India"

for index in range(256):
    vocabulary[index] = bytes([index])

def get_pair_frequencies(tokens):
    pairs = {}

    for index in range(len(tokens) - 1):
        first_code = tokens[index]
        second_code = tokens[index + 1]

        pair_key = (first_code, second_code)
        if pair_key not in pairs:
            pairs[pair_key] = 1
        else:
            pairs[pair_key] += 1

    return pairs

tokens = training_text.encode("utf-8")
pairs = get_pair_frequencies(tokens)

def merge_tokens(tokens, pair, new_id):
    new_tokens = []
    index  = 0
    while index < len(tokens):
        first_token = tokens[index]

        if index + 1 < len(tokens) and (first_token, tokens[index + 1]) == pair:
            new_tokens.append(new_id)
            index += 2
        else:
            new_tokens.append(first_token)
            index += 1
        
    return new_tokens


def bpe(tokens, vocabulary, num_merges=10):
    merges = []
    for i in range(num_merges):
        pairs = get_pair_frequencies(tokens)
        if not pairs:
            break
        
        most_frequent_pair = max(pairs, key=pairs.get)
        merges.append(most_frequent_pair)
        new_id = len(vocabulary)
        vocabulary[new_id] = vocabulary[most_frequent_pair[0]] + vocabulary[most_frequent_pair[1]]
        tokens = merge_tokens(tokens, most_frequent_pair, new_id)

    return tokens, merges

def encode(text, merges):
    """Apply the learned merges in training order to any UTF-8 text."""
    token_ids = list(text.encode("utf-8"))
    # IDs 0 through 255 are reserved for the original bytes.
    for new_id, pair in enumerate(merges, start=256):
        token_ids = merge_tokens(token_ids, pair, new_id)
    return token_ids


tokens, merges = bpe(tokens, vocabulary)
