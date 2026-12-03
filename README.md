# Week 6 – My own ChatGPT on my data (chatgpt-retrieval)

Report: [report/week6_report.pdf](report/week6_report.pdf)

Based on [techleadhd/chatgpt-retrieval](https://github.com/techleadhd/chatgpt-retrieval) and its
[YouTube video](https://youtu.be/9AXP7tCI9PI): ask ChatGPT questions about your own files.

## My documents (`data/`)
| File | Topic |
|---|---|
| `data.txt` | Original sample: my dog's name |
| `cat.pdf` | Original sample: my cat's name (PDF) |
| `my_profile.txt` | Personal profile: hobbies, favorite book/movie/team, study schedule |
| `solar_system.md` | Astronomy notes: planets and space missions |
| `coffee_brewing_guide.txt` | Coffee recipes: pour-over, French press, espresso, cold brew |
| `football_world_cup.txt` | FIFA World Cup history and records |
| `python_tips.md` | Python study notes and what RAG is |
| `hiking_journal.pdf` | Hiking trip journal (PDF) |
| `machine_learning_notes.md` | Machine learning and SVM study notes |
| `favorite_recipes.txt` | Favorite recipes |
| `half_marathon_training.txt` | 12-week half marathon training plan |
| `movies_and_books.md` | Favorite movies and books |
| `travel_bucket_list.txt` | Travel bucket list |
| `semester_schedule.pdf` | Class schedule and deadlines (PDF) |

## Installation
```
pip install -r requirements.txt
```
Optional, to use Chroma as in the video: `pip install -r requirements-chroma.txt`. If chromadb
won't install on your machine, skip it; `chatgpt.py` then uses LangChain's in-memory vector store.
Copy `constants.py.default` to `constants.py` and put your own
[OpenAI API key](https://platform.openai.com/account/api-keys) in it. `constants.py` is in `.gitignore`.

## Changes from the video's code
The video's imports (`langchain.chat_models`, `langchain.vectorstores`, …) no longer exist in current
LangChain, so `chatgpt.py` uses the new packages (`langchain_openai`, `langchain_chroma`,
`langchain_classic`). The steps are the same: load `data/` → split → embed into Chroma →
`ConversationalRetrievalChain` → chat loop with history. Other small changes: it retrieves 4 chunks
instead of 1 (needed with 8 documents), uses `gpt-4o-mini`, and loads `.txt`, `.md` and `.pdf` files
without needing the `unstructured` package. The original script is kept as `chatgpt_original.py`.

## Example usage
```
> python chatgpt.py "what is my dog's name"
Your dog's name is Sunny.

> python chatgpt.py "what is my cat's name"
Your cat's name is Muffy.

> python chatgpt.py
Prompt: What coffee ratio should I use for a V60?
Prompt: Which planet rotates on its side?
Prompt: What did I see on my stargazing night hike?
Prompt: Who won the 2022 World Cup?
Prompt: quit
```
Set `PERSIST = True` in `chatgpt.py` to save the index to `persist/` and reuse it.

## Free option: Ollama (no OpenAI account or API key)
`chatgpt_ollama.py` does the same thing with a model running locally through [Ollama](https://ollama.com).
```
ollama pull llama3.2
ollama pull nomic-embed-text
pip install -r requirements-ollama.txt
python chatgpt_ollama.py "what is my cat's name"
```
Keep the Ollama app running while you use it. Needs Python 3.10–3.14 (3.12 recommended).
