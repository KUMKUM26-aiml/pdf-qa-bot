# 📄 PDF Question Answering Bot

https://pdf-app-bot-xm5exsee8mw5wkgcs5qms5.streamlit.app

Ask questions about any PDF and get answers with the source passages used.

![Demo](screenshots/demo.png)

## How it works

1. Extracts text from the uploaded PDF
2. Splits the text into overlapping chunks
3. Converts chunks to embeddings (`all-MiniLM-L6-v2`)
4. Retrieves the 3 chunks most similar to the question (semantic search)
5. Extracts the answer with `deepset/roberta-base-squad2`

## Tech stack

Python, Sentence-Transformers, Hugging Face Transformers, PyPDF, Streamlit

## Run locally

```bash
git clone https://github.com/KUMKUM26-aiml/pdf-qa-bot.git
cd pdf-qa-bot
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Limitations

- Does not work on scanned PDFs (no OCR)
- Returns short extracted answers, not full sentences
- Tables and multi-column layouts may extract poorly

## Future improvements

- Use an LLM to generate full-sentence answers
- Add OCR support
- Store embeddings in a vector database (FAISS)