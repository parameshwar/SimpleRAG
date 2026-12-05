from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.vectorstores import InMemoryVectorStore
from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage,HumanMessage,AIMessage
from dotenv import load_dotenv
from app.config import settings
from langchain_pinecone  import PineconeVectorStore
import os

load_dotenv()

print("Initializing components")

embeddings = HuggingFaceEmbeddings(model_name="kenrogers/gte-ft-yt-2")

vector_store = PineconeVectorStore(index_name= os.environ["PINECONE_INDEX"],embedding=embeddings)

retriever = vector_store.as_retriever(search_type='similarity',search_kwargs={'k':4})

SYSTEM_PROMPT = """You are a helpful assistant answering questions about a motor insurance certificate.
Use only the context below. If the answer isn't in the context, say you can't find it.

Context:
{context}"""

def get_llm():
    return init_chat_model(settings.agent_model)
    
def main():
    print("Retrieving...")

    while True:
        history =[]
        question = input("Enter your question (or 'quit' to exit): ")
        if question.lower() == 'quit':
            break
        
        # Step 1: Retrieve relevant documents
        results = retriever.invoke(question)

        if not results:
            print("No relevance information is found")

        # Step 2: Format documents into context string
        formatted_documents = format_docs(results)

        # Step 3: Invoke LLM with the formatted messages
        answer = get_answer(history, question, formatted_documents)

        # Step 4: Show the output 
        print(f"\nAssistant: {answer}")

def get_answer(history, question, formatted_documents):
    llm = get_llm()
    messages = [SystemMessage(SYSTEM_PROMPT.format(context=(formatted_documents))),*history,HumanMessage(content=question),]
    answer = llm.invoke(messages).content
    if isinstance(answer, list):
        answer = "\n".join(
                block.get("text", "")
                for block in answer
                if isinstance(block, dict) and block.get("type") == "text"
            )
    history.append(HumanMessage(content=question))
    history.append(AIMessage(content=answer))
    return answer

def format_docs(results):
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
    return formatted_documents

if __name__ == "__main__":
    main()
