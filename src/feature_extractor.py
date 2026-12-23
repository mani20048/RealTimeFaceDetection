
import numpy as np


def extract_features(aligned_face, recognizer):

    # Generate face embedding using SFace
    embedding = recognizer.feature(aligned_face)

    # Convert embedding into a NumPy array
    embedding = np.array(embedding, dtype=np.float32)

    # Normalize the embedding
    embedding = embedding.flatten()

    norm = np.linalg.norm(embedding)

    if norm == 0:
        raise ValueError("Invalid face embedding")

    embedding = embedding / norm

    return embedding
