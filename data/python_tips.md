# My Python Study Notes

- Use a **virtual environment** for each project: `python -m venv .venv`, then activate it.
- **List comprehension**: `squares = [x * x for x in range(10)]`.
- **f-strings** format text: `f"Hello {name}, you are {age} years old"`.
- `enumerate()` gives the index and the value: `for i, item in enumerate(items):`.
- `zip()` walks over two lists together: `for a, b in zip(list1, list2):`.
- Use `with open("file.txt") as f:` so files are closed automatically.
- **Dictionaries**: `d.get("key", default)` avoids a KeyError when the key is missing.
- **pandas** basics: `pd.read_csv("file.csv")`, `df.head()`, `df.describe()`, `df.groupby("col").mean()`.
- Never commit API keys to Git; keep them in a file listed in `.gitignore` (like `constants.py`) or in environment variables.

## What is RAG?
Retrieval-Augmented Generation (RAG) means: split your documents into chunks, turn each chunk
into an embedding vector, store the vectors in a vector database (here, Chroma), and at question time
retrieve the most similar chunks and give them to the LLM as context. This is how chatgpt.py answers
questions about my own files.
