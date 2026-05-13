import os
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv

load_dotenv()

def load_documents(file_path="docs"):
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
    
    #Load documents from the specified path
    loader = DirectoryLoader(
        file_path,
        glob = "*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"}
    )

    documents = loader.load()

    if len(documents) == 0:
        raise ValueError(f"No documents found in the specified path: {file_path}")
    
    print (f"Loaded {len(documents)} documents from {file_path}")

    #print(documents[0].page_content[:500])  # Print the first 500 characters of the first document for verification
    
    return documents


def split_documents(documents,chunk_size = 1000, chunk_overlap = 200):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = text_splitter.split_documents(documents)

    print(f"Split documents into {len(chunks)} chunks with chunk size {chunk_size} and overlap {chunk_overlap}")
    print(f"First chunk content: {chunks[0].page_content[:500]}")  # Print the first 500 characters of the first chunk for verification
    return chunks


def create_vectore_store(chunks,persist_directory="db/chroma_db"):
    #embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")
    embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    VectorStore = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=persist_directory,
        collection_metadata = {"hnsw:space": "cosine"}
    )

    return VectorStore

def main():
    print("Starting the ingestion pipeline...")

        # Load documents
    documents = load_documents(file_path="docs")

    chunks = split_documents(documents)

    vector_store = create_vectore_store(chunks)

if __name__ == "__main__":
    main()