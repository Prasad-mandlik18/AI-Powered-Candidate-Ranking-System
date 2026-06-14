import numpy as np
import faiss

# Load embeddings
embeddings = np.load("data/candidate_embeddings.npy").astype("float32")

print("Embeddings shape:", embeddings.shape)

# Create FAISS index
dimension = embeddings.shape[1]  # 384
index = faiss.IndexFlatIP(dimension)  # Inner Product (good for normalized vectors)

# Add embeddings
index.add(embeddings)

print("Total vectors indexed:", index.ntotal)

# Save index
faiss.write_index(index, "data/candidate_index.faiss")

print(" FAISS index saved to data/candidate_index.faiss")