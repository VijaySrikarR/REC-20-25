# Defence RAG Retrieval System

## Overview

This project implements a Retrieval-Augmented Generation (RAG) pipeline for Defence Policy documents. The system loads PDF documents, splits them into semantic chunks, generates vector embeddings, stores them in a FAISS vector database, and retrieves relevant policy sections based on user queries.

## Features

* PDF document ingestion
* Semantic chunking
* HuggingFace sentence embeddings
* FAISS vector database
* Semantic similarity search
* Source and page citation retrieval

## Tech Stack

* Python
* LangChain
* HuggingFace Embeddings
* FAISS
* PyPDF
* VS Code

## Project Workflow

PDF Documents
→ Document Loading
→ Text Chunking
→ Embedding Generation
→ FAISS Indexing
→ Semantic Search
→ Relevant Context Retrieval

## Example Query

Question:
What is the age of compulsory retirement?

Retrieved Answer:
No sailor shall be retained in the Service after attaining the age of 55 years.

Source:
RegsNavyIV.pdf | Page 27

## How to Run

Install dependencies:

pip install -r requirements.txt

Build the index:

python ingest.py

Run retrieval:

python query.py

## Future Enhancements

* LLM-based answer generation
* Streamlit interface
* Evaluation pipeline
* Multi-document retrieval
