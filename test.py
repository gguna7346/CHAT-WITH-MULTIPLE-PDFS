from langchain_google_genai import GoogleGenerativeAIEmbeddings
import os

api_key = os.getenv("AIzaSyDp4k1Hou3Y_KNRIs6XmfFMYWarEzAvpqE")
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/embedding-001",
    api_key=api_key
)
result = embeddings.embed_query("test")
print("✓ API is working!" if result else "✗ Failed")