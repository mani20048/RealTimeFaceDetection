
import json
import numpy as np
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent

DATABASE_PATH = ROOT / "database" / "embeddings" / "faces.json"


def save_embedding(name, embeddings):

    DATABASE_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    if DATABASE_PATH.exists():
        with open(DATABASE_PATH, "r") as file:
            data = json.load(file)
    else:
        data = {}

    # Store multiple embeddings for each person
    data[name] = [
        embedding.tolist()
        for embedding in embeddings
    ]

    with open(DATABASE_PATH, "w") as file:
        json.dump(data, file, indent=4)

    print(f"{name} registered successfully!")


def load_embeddings():

    if not DATABASE_PATH.exists():
        return {}

    with open(DATABASE_PATH, "r") as file:
        data = json.load(file)

    return {
        name: np.array(embeddings, dtype=np.float32)
        for name, embeddings in data.items()
    }
