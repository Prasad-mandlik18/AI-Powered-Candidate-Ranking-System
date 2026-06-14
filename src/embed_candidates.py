import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer

# Load candidate texts
df = pd.read_csv("data/candidate_texts.csv")

print("Loading embedding model...")
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# Encode in batches
embeddings = model.encode(
    df["candidate_text"].tolist(),
    batch_size=256,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=True
)

# Save embeddings
np.save("data/candidate_embeddings.npy", embeddings)

print(" Embeddings saved!")
print("Shape:", embeddings.shape)