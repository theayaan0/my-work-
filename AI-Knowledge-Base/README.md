# PaperTrail — AI PDF Knowledge Base

PaperTrail is a small Retrieval-Augmented Generation (RAG) app. Upload research papers or company PDFs, index them with LangChain and ChromaDB, then ask questions in a chat interface. Answers are grounded in retrieved PDF passages and cite source labels such as `[S1]`; the source panel shows the PDF name, page number, and matching excerpt.

## What it does

- Reads selectable PDF files with LangChain's `PyPDFLoader`
- Splits pages into overlapping text chunks
- Creates embeddings with OpenAI `text-embedding-3-small`
- Persists vectors in a local ChromaDB collection under `.data/chroma`
- Retrieves relevant chunks for each question
- Uses a LangChain `ChatOpenAI` model to write an answer grounded in those chunks
- Shows source file, page, and excerpt for each citation
- Keeps the API key out of source files and does not upload PDFs to GitHub

## Run locally

1. Install Python 3.10 or newer.
2. Open a terminal in this folder and create/activate a virtual environment:

   **Windows PowerShell**

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   **macOS / Linux**

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Copy `.env.example` to `.env` and add your OpenAI API key, or enter it in the app sidebar:

   ```env
   OPENAI_API_KEY=your_openai_api_key
   ```

5. Start the app:

   ```bash
   streamlit run app.py
   ```

6. Upload PDF documents in the sidebar and click **Index selected PDFs**. Indexing replaces the current local knowledge base with the PDFs selected in that action.

## Project layout

```text
ai-knowledge-base/
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

Uploaded PDFs, extracted page text, and the local vector store live under `.data/`, which is excluded from Git. Keep private company documents local and use only documents you are allowed to process. OpenAI API usage may incur charges based on your account and current pricing.

## RAG flow

```text
PDF files → page extraction → overlapping chunks → OpenAI embeddings → local ChromaDB
Question → similarity search → relevant chunks with page metadata → answer with citations
```

## Notes

- The app uses OpenAI both for embeddings and answer generation.
- Scanned PDFs without a text layer need OCR before indexing.
- Source labels refer to the excerpts retrieved for the current answer; verify important claims against the cited page.
