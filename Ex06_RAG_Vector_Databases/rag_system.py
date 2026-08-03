"""
Ex. No: 6 - Retrieval-Augmented Generation (RAG) System Using Vector Databases

Builds a RAG pipeline: documents are embedded with a sentence-transformer,
stored in a FAISS vector index, the top-k most relevant chunks are retrieved
for a user query by similarity search, and an LLM generates a final answer
grounded in the retrieved context.
"""

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


def main():
    # 1. Knowledge base
    documents = [
        "The Eiffel Tower is located in Paris, France and was completed in 1889.",
        "Retrieval-Augmented Generation combines document retrieval with text generation.",
        "Python is a popular high-level programming language used in AI development.",
        "Vector databases store embeddings and support fast similarity search.",
    ]

    # 2. Embed documents
    embed_model = SentenceTransformer("all-MiniLM-L6-v2")
    doc_embeddings = embed_model.encode(documents)

    # 3. Build FAISS index
    dimension = doc_embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(doc_embeddings))

    # 4. Query and retrieve top-2 relevant chunks
    query = "What is RAG in AI?"
    query_embedding = embed_model.encode([query])
    distances, indices = index.search(np.array(query_embedding), k=2)
    retrieved_chunks = [documents[i] for i in indices[0]]

    # 5. Build augmented prompt and generate answer
    context = " ".join(retrieved_chunks)
    prompt = f"Context: {context}\nQuestion: {query}\nAnswer:"

    gen_tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-base")
    gen_model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")
    gen_inputs = gen_tokenizer(prompt, return_tensors="pt")
    answer_ids = gen_model.generate(**gen_inputs, max_new_tokens=60)
    answer = gen_tokenizer.decode(answer_ids[0], skip_special_tokens=True)

    print("Query:", query)
    print("Retrieved Context:", retrieved_chunks)
    print("Answer:", answer)


if __name__ == "__main__":
    main()
