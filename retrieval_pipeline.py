from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv

load_dotenv()

persist_directory="db/chroma_db"

embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

db = Chroma(
    persist_directory=persist_directory,
    embedding_function=embedding_model, 
    collection_metadata={"hnsw:space": "cosine"}
)

query = "What is the Future of LLms"

retriever = db.as_retriever(search_kwargs={"k": 5})

relavant_docs = retriever.invoke(query)

for i,doc in enumerate(relavant_docs):
    print(f"Document {i+1}:")
    print(doc.page_content[:500])  # Print the first 500 characters of the document for verification
    print("\n---\n")