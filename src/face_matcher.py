
import numpy as np


def calculate_similarity(embedding1, embedding2):

    embedding1 = embedding1 / np.linalg.norm(embedding1)
    embedding2 = embedding2 / np.linalg.norm(embedding2)

    return float(np.dot(embedding1, embedding2))


def recognize_face(query_embedding, database, threshold=0.40):

    best_match = "Unknown"
    highest_similarity = -1.0

    for name, stored_embeddings in database.items():

        similarities = []

        for stored_embedding in stored_embeddings:

            similarity = calculate_similarity(
                query_embedding,
                stored_embedding
            )

            similarities.append(similarity)

        # Average similarity across the person's samples
        person_similarity = np.mean(similarities)

        if person_similarity > highest_similarity:

            highest_similarity = person_similarity
            best_match = name

    if highest_similarity < threshold:
        return "Unknown", highest_similarity

    return best_match, highest_similarity
