from langchain.messages import HumanMessage, SystemMessage, SystemMessage
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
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


combined_input = f"""Based on the following retrieved documents, answer the question: {query}

Documents:
{chr(10).join([doc.page_content for doc in relavant_docs])}

Please provide a comprehensive answer to the question using the information from the documents.If the documents do not contain enough information to answer the question, please indicate that as well.
"""

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0,
    groq_api_key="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"
)

messages = [
    SystemMessage(content="You are a helpful assistant that provides comprehensive answers based on retrieved documents."),
    HumanMessage(content=combined_input)
]

result = llm.invoke(messages)

print ("Answer:")
print(result)