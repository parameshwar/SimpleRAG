import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone  import PineconeVectorStore
from dotenv import load_dotenv

load_dotenv()

if __name__ == "__main__":
    loader = PyPDFLoader("Certificate of Motor Insurance.pdf")
    documents = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
    )
    print("Splitting...")
    docs = text_splitter.split_documents(documents)
    print(f"Created {len(docs)} chunks")

    embeddings = HuggingFaceEmbeddings(model_name="kenrogers/gte-ft-yt-2")

    print("ingesting...")
    PineconeVectorStore.from_documents(
        docs, embeddings, index_name=os.environ["PINECONE_INDEX"]
    )
    print("finish")

    