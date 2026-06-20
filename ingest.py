from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

DATA_DIR = "data"
INDEX_DIR = "faiss_index"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100


def load_documents():
    documents = []

    pdf_files = list(Path(DATA_DIR).glob("*.pdf"))

    if not pdf_files:
        raise Exception(f"No PDF files found in '{DATA_DIR}'")

    print(f"Found {len(pdf_files)} PDF(s)\n")

    for pdf in pdf_files:
        print(f"Loading: {pdf.name}")

        loader = PyPDFLoader(str(pdf))
        docs = loader.load()

        for doc in docs:
            doc.metadata["source"] = pdf.name

        documents.extend(docs)

    return documents


def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    chunks = splitter.split_documents(documents)

    return chunks


def create_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


def build_index(chunks):
    embeddings = create_embeddings()

    print("\nCreating embeddings and FAISS index...")

    db = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    db.save_local(INDEX_DIR)

    print(f"\nIndex saved to '{INDEX_DIR}'")


def main():
    print("\nLoading documents...")
    docs = load_documents()

    print(f"\nLoaded {len(docs)} pages")

    print("\nSplitting documents...")
    chunks = split_documents(docs)

    print(f"Created {len(chunks)} chunks")

    build_index(chunks)

    print("\nIngestion complete!")


if __name__ == "__main__":
    main()