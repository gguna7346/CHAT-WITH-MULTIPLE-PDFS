import langchain
print(f"LangChain version: {langchain.__version__}")

# Try different import paths
paths_to_try = [
    "from langchain.memory import ConversationBufferMemory",
    "from langchain_core.memory import ConversationBufferMemory", 
    "from langchain_community.memory import ConversationBufferMemory",
    "from langchain.chains import ConversationalRetrievalChain",
]

for path in paths_to_try:
    try:
        exec(path)
        print(f"✓ {path}")
    except Exception as e:
        print(f"✗ {path}")
        print(f"  Error: {e}")
