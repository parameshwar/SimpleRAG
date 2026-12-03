from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.vectorstores import InMemoryVectorStore
from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage,HumanMessage,AIMessage
from dotenv import load_dotenv

load_dotenv()

SYSTEM_PROMPT = """You are a helpful assistant answering questions about a motor insurance certificate.
Use only the context below. If the answer isn't in the context, say you can't find it.

Context:
{context}"""

def load_data():
    loader = PyPDFLoader("Certificate of Motor Insurance.pdf")
    documents = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
    )
    docs = text_splitter.split_documents(documents)
    return docs

def get_embeddings():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

def build_vector_store(docs,model):
    return InMemoryVectorStore.from_documents(docs,model)

def get_llm():
    return init_chat_model("anthropic:claude-haiku-5-5")
    
def main():
    print("Hello from simplerag!")
    docs = load_data()
    vector_store = build_vector_store(docs,get_embeddings())

    retriever = vector_store.as_retriever(search_type='similarity',search_kwargs={'k':4})
    question = "who is the prime minister?"
    results = retriever.invoke(question)

    if not results:
        print("No relevance information is found")

    formatted_documents = []

    for index, document in enumerate(results, start=1):
        source = document.metadata.get("source", "Unknown source")
        page = document.metadata.get("page", "Unknown page")

        formatted_documents.append(
            f"Document {index}\n"
            f"Source: {source}\n"
            f"Page: {page}\n"
            f"Content: {document.page_content}"
        )

    "\n\n".join(formatted_documents)

    llm = get_llm()
    messages = [SystemMessage(SYSTEM_PROMPT.format(context=(formatted_documents))),HumanMessage(question)]
    response = llm.invoke(messages)
    print(f"\nAssistant: {response.content}")

if __name__ == "__main__":
    main()
