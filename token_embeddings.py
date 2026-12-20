import random


def initialize_embeddings(vocab_size, embedding_dim):
    embedding_matrix = []
    for i in range(vocab_size):
        values = []
        
        for j in range(embedding_dim):
            value = random.uniform(-0.1, 0.1)
            values.append(value)

        embedding_matrix.append(values)
    return embedding_matrix

def embedding_lookups(token_ids, embedding_matrix):
    return list(map(lambda token_id: embedding_matrix[token_id], token_ids))

def add_vectors(a, b):
    if len(a) != len(b):
        raise ValueError("Vectors must have the same length")
    return [x + y for x, y in zip(a, b)]

def get_input_embeddings(
    token_ids,
    token_embedding_matrix,
    positional_embedding_matrix
):
    embedding_matrix = embedding_lookups(token_ids, token_embedding_matrix)
    positional_ids = list(map(lambda x: x, list(range(len(token_ids)))))
    positional_matrix = embedding_lookups(positional_ids, positional_embedding_matrix)

    return [
        add_vectors(token_vector, position_vector)
        for token_vector, position_vector in zip(embedding_matrix, positional_matrix)
    ]



vocab_size = 266
embedding_dim = 8
context_length = 32

token_embedding_matrix = initialize_embeddings(
    vocab_size, embedding_dim
)

positional_embedding_matrix = initialize_embeddings(
    context_length, embedding_dim
)
