"""Chat with a local AI model about your own documents, using Ollama (free, no API key).

Same steps as chatgpt.py and the video (load data/ -> split -> embed into a vector
store -> ConversationalRetrievalChain -> chat loop with history), but the model and
the embeddings run on your own computer through Ollama instead of OpenAI.

Before the first run, start the Ollama app and download the two models:
  ollama pull llama3.2
  ollama pull nomic-embed-text

Usage:
  python chatgpt_ollama.py                      # interactive chat
  python chatgpt_ollama.py "what is my dog's name"
"""
import sys

from langchain_classic.chains import ConversationalRetrievalChain
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader, TextLoader
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

DATA_DIR = "data/"
CHAT_MODEL = "llama3.2"            # any chat model you have pulled in Ollama
EMBED_MODEL = "nomic-embed-text"   # embedding model used to index the documents
TOP_K = 4                          # chunks retrieved per question


def load_documents():
  """Load every .txt, .md and .pdf file in data/."""
  docs = []
  for pattern, loader_cls in [("**/*.txt", TextLoader), ("**/*.md", TextLoader), ("**/*.pdf", PyPDFLoader)]:
    kwargs = {"encoding": "utf-8"} if loader_cls is TextLoader else {}
    loader = DirectoryLoader(DATA_DIR, glob=pattern, loader_cls=loader_cls, loader_kwargs=kwargs)
    docs.extend(loader.load())
  return docs


def build_vectorstore():
  docs = load_documents()
  print(f"Loaded {len(docs)} document(s)/page(s) from {DATA_DIR}")
  splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
  chunks = splitter.split_documents(docs)
  print(f"Indexing {len(chunks)} chunk(s) with {EMBED_MODEL}...\n")
  return InMemoryVectorStore.from_documents(chunks, OllamaEmbeddings(model=EMBED_MODEL))


def main():
  query = sys.argv[1] if len(sys.argv) > 1 else None

  try:
    vectorstore = build_vectorstore()
  except Exception as e:
    sys.exit(f"Could not reach Ollama or the '{EMBED_MODEL}' model: {e}\n"
             f"Is the Ollama app running? Did you run: ollama pull {EMBED_MODEL}")

  chain = ConversationalRetrievalChain.from_llm(
    llm=ChatOllama(model=CHAT_MODEL, temperature=0),
    retriever=vectorstore.as_retriever(search_kwargs={"k": TOP_K}),
  )

  chat_history = []
  while True:
    if not query:
      query = input("Prompt: ")
    if query in ["quit", "q", "exit"]:
      sys.exit()
    result = chain.invoke({"question": query, "chat_history": chat_history})
    print(result["answer"])

    chat_history.append((query, result["answer"]))
    query = None


if __name__ == "__main__":
  main()
