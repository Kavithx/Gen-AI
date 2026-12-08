
from openai import OpenAI
import numpy as np

client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama",
)

# Create Embedding Function
def create_embedding(content):
    embedding = client.embeddings.create(
        model="nomic-embed-text",
        input=content,
    ).data[0].embedding

    return embedding


# Input Text
text1 = "Python is a programming language."
text2 = "python is used for software development."

# Generate Embeddings
embedding1 = create_embedding(text1)
embedding2 = create_embedding(text2)

# Print Embedding Dimensions
print(len(embedding1))
print(len(embedding2))


# Cosine Similarity Function
def cosine_similarity(vector1, vector2):
    v1 = np.array(vector1)
    v2 = np.array(vector2)

    return np.dot(v1, v2) / (
        np.linalg.norm(v1) *
        np.linalg.norm(v2)
    )


# Calculate Similarity Score
score = cosine_similarity(
    embedding1,
    embedding2
)

print("Similarity Score", score)
