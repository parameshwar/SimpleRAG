import os 
from dotenv import load_dotenv
from pinecone import Pinecone,ServerlessSpec

load_dotenv()

if __name__ == "__main__":
 pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
 index = os.environ["PINECONE_INDEX"]
 
 if pc.has_index(index):
  print(f"Index '{index}' found, deleting...")
  pc.delete_index(index)

 pc.create_index(
        name=index,
        vector_type="dense",
        dimension=1536,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )
 print(f"Index '{index}' created")