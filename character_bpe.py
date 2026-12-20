# -------------------------------------------------------------------------------------
# ******** Character Byte Pair Encoding Intuition ***********
# Initially we have a corpus with frequency of each word in a training paragraph/data. 
# then we create a vocabulary out of it each char as key and index as value, to give unique id to each char in vocabulary.
# then we create a tokenised corpus where we convert each word into a tuple of chars to be used as key and frequency as value of the tokenised corpus dictionary.
# then we start merging frequently occuring pairs and update the tokenised corpus and also update vocabulary
# and we also store merge rules which is a list of frequent pairs, it will be needed to tokenize a new word.
# lets say if we get a new word, we can pass it through merge rules to tokenise it and then add it to tokenised corpus.
# -------------------------------------------------------------------------------------

# We start with a corpus. "low": 5 means we saw the word "low" five times in our training data/paragrapgh etc.
corpus = {
    "low": 5,
    "lower": 2,
    "newest": 6,
    "wildest": 3
}

# We give each character an unique ID the first time we see it.
# l : 0
# o : 1
# w : 2 and so on...
vocabulary = {}

for word in corpus:
    for char in word:
        if char not in vocabulary:
            vocabulary[char] = len(vocabulary)

print(vocabulary)

# For ease of processing we convert word into a tuple of chars
# "lower": 5 is converted into ("l", "o", "w", "e", "r") : 5
# and so does other words in the corpus
tokenized_corpus = {}

for word, frequency in corpus.items():
    tokens = tuple(word)
    tokenized_corpus[tokens] = frequency


print(tokenized_corpus)

num_merges = 10

# We go through each tokenised word.
# and compare 2 adjacent chars/tokens
# for ex - "l", "o" how many times "lo" comes together in tokenized_corpus
# return a dictionary which contains all the pairs with their frequency of occurance
def get_pair_frequencies(tokenized_corpus):
    pair_frequencies = {}

    for tokens, frequency in tokenized_corpus.items():        
        for index in range(len(tokens) - 1):
            first_token = tokens[index]
            second_token = tokens[index + 1]
            pair_key = (first_token, second_token)
            if pair_key not in pair_frequencies:
                pair_frequencies[pair_key] = frequency
            else:
                pair_frequencies[pair_key] += frequency


    return pair_frequencies

def merge_tokens(tokens, most_frequent_pair):
    new_tokens = []
    index = 0

    while index < len(tokens):
        first_token = tokens[index]
        if index + 1 < len(tokens) and (first_token, tokens[index + 1]) == most_frequent_pair:
            new_tokens.append(first_token + tokens[index + 1])
            index += 2
        else:
            new_tokens.append(first_token)
            index += 1

    return tuple(new_tokens)
        

def bpe(tokenized_corpus, vocabulary, num_merges):
    iteration = 0
    merges = []

    while iteration < num_merges:
        pair_frequencies = get_pair_frequencies(tokenized_corpus)
        if not pair_frequencies:
            break
        
        # here we find most frequenctly occuring pair
        most_frequent_pair = max(pair_frequencies, key=pair_frequencies.get)
        merges.append(most_frequent_pair)
        new_corpus = {}

        for tokens, frequency in tokenized_corpus.items():
            merged_tokens = merge_tokens(tokens, most_frequent_pair)
            new_corpus[merged_tokens] = frequency

        tokenized_corpus = new_corpus
        vocabulary[most_frequent_pair[0] + most_frequent_pair[1]] = len(vocabulary)
        iteration += 1

    return tokenized_corpus, vocabulary, merges


tokenized_corpus, vocabulary, merges = bpe(
    tokenized_corpus, vocabulary, num_merges
)

def encode_vocabulary(tokens, vocabulary):
    return list(map(lambda token: vocabulary[token], tokens))

# Returns the token ids or unique ids for the given word based on vocabulary and merge rules.
def encode(word, vocabulary, merges):
    tokens = tuple(word)
    
    for pair in merges:
        tokens = merge_tokens(tokens, pair)

    return encode_vocabulary(tokens, vocabulary)



encoded_corpus = list(map(lambda x: encode_vocabulary(x, vocabulary), tokenized_corpus.keys()))
encoded_new_word = encode("lowest", vocabulary, merges)

reverse_vocabulary = {
        value: key
        for key, value in vocabulary.items()
    }

# Returns the word from the vocabulary for the provided token ids
def decode(token_ids, reverse_vocabulary):
    return "".join(reverse_vocabulary[token_id] for token_id in token_ids)
