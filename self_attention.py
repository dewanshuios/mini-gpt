import math


def weighted_sums(vectors, weights):
    # [1, 2] [2, 4] [0.2, 0.4]
    if len(vectors) == 0:
        raise ValueError("Vectors can not be empty")

    if len(vectors) != len(weights):
        raise ValueError("Mismatched length")

    result = [0] * len(vectors[0])

    for vector, weight in zip(vectors, weights):
        if len(vector) != len(result):
            raise ValueError("All vectors must have the same length")

        new_vector = [weight * value for value in vector]
        result = [x + y for x, y in zip(result, new_vector)]

    return result


def dot(a, b):
    if len(a) != len(b):
        raise ValueError("Length mismatch")

    result = 0
    for x, y in zip(a, b):
        result += x * y

    return result


def attention_scores(embeddings, target_index):
    if not embeddings:
        raise ValueError("Embeddings cannot be empty")
    if not 0 <= target_index < len(embeddings):
        raise ValueError("Target index out of range")

    target_embedding = embeddings[target_index]
    index = 0
    score = []

    while index <= target_index:
        embedding = embeddings[index]
        score.append(
            dot(embedding, target_embedding)
        )
        index += 1
    return score


def softmax(scores):
    if not scores:
        raise ValueError("Scores cannot be empty")

    largest_score = max(scores)
    updated_scores = [
        score - largest_score
        for score in scores
    ]
    exponents = [
        math.exp(score)
        for score in updated_scores
    ]
    total = sum(exponents)
    return [
        exp / total
        for exp in exponents
    ]


def context_vector(embeddings, target_index):
    scores = attention_scores(
        embeddings,
        target_index
    )

    attention_weights = softmax(scores)

    return weighted_sums(embeddings[:target_index + 1], attention_weights)
