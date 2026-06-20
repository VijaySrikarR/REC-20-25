from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

print("Loading embeddings...")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

print("Loading FAISS index...")

db = FAISS.load_local(
    "faiss_index",
    embeddings,
    allow_dangerous_deserialization=True
)

print("RAG System Ready!")

SIMILARITY_THRESHOLD = 1.10

while True:

    question = input("\nAsk a question (or type exit): ")

    if question.lower() == "exit":
        break

    results = db.similarity_search_with_score(
        question,
        k=3
    )

    if not results:
        print("\nAnswer:")
        print("I could not find the answer in the document.")
        continue

    best_doc, best_score = results[0]

    if best_score > SIMILARITY_THRESHOLD:

        print("\nAnswer:")
        print("I could not find the answer in the document.")

        print("\nReason:")
        print("The question does not appear to be covered by the uploaded document.")

        continue

    print(f"\nSimilarity Score: {best_score:.4f}")

    print("\nANSWER")
    print("=" * 50)

    print(best_doc.page_content.strip())

    print("\nSOURCE")
    print("=" * 50)

    source = best_doc.metadata.get(
        "source",
        "Unknown"
    )

    page = best_doc.metadata.get(
        "page",
        "Unknown"
    )

    print(f"{source} | Page {page}")