"""Chat with ChatGPT about your own documents (week 6 exercise).

Based on techleadhd/chatgpt-retrieval (YouTube: https://youtu.be/9AXP7tCI9PI).
The original script imports from `langchain.chat_models`, `langchain.vectorstores`,
etc. Those paths were removed in LangChain 0.2+/1.x, so this version keeps the
same steps (load -> index -> ConversationalRetrievalChain -> chat loop) but
imports from the current packages. The original is kept as chatgpt_original.py.

Usage:
  python chatgpt.py                      # interactive chat
  python chatgpt.py "what is my dog's name"
"""
import os
import sys

from langchain_classic.chains import ConversationalRetrievalChain
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader, TextLoader
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

try:  # Chroma (as in the video) is used when installed; it is optional because
  from langchain_chroma import Chroma  # chromadb has no ready-made install for some Macs.
except ImportError:
  Chroma = None

import constants

os.environ["OPENAI_API_KEY"] = constants.APIKEY

# Enable to save to disk & reuse the index (for repeated queries on the same data)
PERSIST = False

DATA_DIR = "data/"
MODEL = "gpt-4o-mini"  # the video used "gpt-3.5-turbo"
TOP_K = 4              # chunks retrieved per question (the video used 1)


def load_documents():
  """Load every .txt, .md and .pdf file in data/."""
  docs = []
  for pattern, loader_cls in [("**/*.txt", TextLoader), ("**/*.md", TextLoader), ("**/*.pdf", PyPDFLoader)]:
    kwargs = {"encoding": "utf-8"} if loader_cls is TextLoader else {}
    loader = DirectoryLoader(DATA_DIR, glob=pattern, loader_cls=loader_cls, loader_kwargs=kwargs)
    docs.extend(loader.load())
  return docs


def build_vectorstore():
  embeddings = OpenAIEmbeddings()
  saved_index = "persist/index.json"
  if PERSIST and os.path.exists("persist"):
    print("Reusing index...\n")
    if Chroma:
      return Chroma(persist_directory="persist", embedding_function=embeddings)
    return InMemoryVectorStore.load(saved_index, embeddings)

  docs = load_documents()
  print(f"Loaded {len(docs)} document(s)/page(s) from {DATA_DIR}")
  splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
  chunks = splitter.split_documents(docs)
  print(f"Indexed {len(chunks)} chunk(s) using {'Chroma' if Chroma else 'an in-memory vector store'}\n")
  if Chroma:
    kwargs = {"persist_directory": "persist"} if PERSIST else {}
    return Chroma.from_documents(chunks, embeddings, **kwargs)
  vectorstore = InMemoryVectorStore.from_documents(chunks, embeddings)
  if PERSIST:
    os.makedirs("persist", exist_ok=True)
    vectorstore.dump(saved_index)
  return vectorstore


def main():
  query = sys.argv[1] if len(sys.argv) > 1 else None

  vectorstore = build_vectorstore()
  chain = ConversationalRetrievalChain.from_llm(
    llm=ChatOpenAI(model=MODEL),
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
