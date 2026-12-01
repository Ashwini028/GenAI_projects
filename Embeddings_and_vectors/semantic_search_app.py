# semantic_search_app.py
# A small command line app: ask a question, get the top 3 matching chunks.

import chromadb  # the vector database
from sentence_transformers import SentenceTransformer  # embedding model

FILES = ["sample.txt", "notes.txt"]  # files to search in


def load_txt(filename):
    # Open the file for reading; "with" closes it automatically
    with open(filename, "r", encoding="utf-8") as f:
        # Return the whole text as one string
        return f.read()


def chunk_by_paragraph(text, max_chars=400):
    # Split the text at blank lines into paragraphs
    paragraphs = text.split("\n\n")
    chunks = []  # final list of chunks
    current = ""  # the chunk we are building now
    for para in paragraphs:
        para = para.strip()  # remove extra spaces at both ends
        if not para:
            continue  # skip empty paragraphs
        # If the paragraph fits in the current chunk, join it
        if len(current) + len(para) + 1 <= max_chars:
            current = (current + " " + para).strip()
        else:
            # It does not fit: save the finished chunk
            if current:
                chunks.append(current)
            # Start a new chunk with this paragraph
            current = para
    # Save the last chunk too
    if current:
        chunks.append(current)
    return chunks


def build_index(collection, model):
    # Go through the files one by one
    for filename in FILES:
        text = load_txt(filename)  # read the file
        chunks = chunk_by_paragraph(text)  # split it into chunks
        # Turn every chunk into a vector; tolist() makes plain Python lists
        embeddings = model.encode(chunks).tolist()
        # A unique id for every chunk, like sample.txt_0, sample.txt_1
        ids = [f"{filename}_{i}" for i in range(len(chunks))]
        # Extra information stored with every chunk
        metadatas = [{"source": filename, "chunk_id": i} for i in range(len(chunks))]
        # upsert = add new chunks, or update them if the id already exists
        collection.upsert(
            ids=ids,
            documents=chunks,
            embeddings=embeddings,
            metadatas=metadatas,
        )
    print("Total chunks in Chroma:", collection.count())


def search(collection, model, question, k=3):
    # Turn the question into a vector with the same model
    q_emb = model.encode(question).tolist()
    # Ask Chroma for the k closest chunks
    results = collection.query(query_embeddings=[q_emb], n_results=k)
    # Chroma returns lists of lists; [0] is the answer for our one question
    docs = results["documents"][0]
    metas = results["metadatas"][0]
    dists = results["distances"][0]
    # Print each result: smaller distance means closer meaning
    for rank, (doc, meta, dist) in enumerate(zip(docs, metas, dists), start=1):
        print(f"\n{rank}. distance={dist:.3f}  source={meta['source']}  chunk={meta['chunk_id']}")
        print("   ", doc[:200])


def main():
    # Load the embedding model and open the saved Chroma database
    model = SentenceTransformer("all-MiniLM-L6-v2")
    client = chromadb.PersistentClient(path="chroma_db")
    collection = client.get_or_create_collection(
        name="search_app", metadata={"hnsw:space": "cosine"}
    )
    # Save all the chunks in Chroma (safe to run again, upsert)
    build_index(collection, model)
    print("Type your question. Type 'quit' to stop.")
    # Keep asking until the user types quit
    while True:
        question = input("\nQuestion: ").strip()
        if question.lower() == "quit":
            print("Bye!")
            break
        if not question:
            continue  # empty input: ask again
        search(collection, model, question)


if __name__ == "__main__":
    main()