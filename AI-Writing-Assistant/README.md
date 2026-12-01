# WriteWise AI — AI Writing Assistant

A beginner-friendly Python app that uses OpenAI or Google Gemini to create blog posts, draft emails, explain code, and write social media posts. It includes prompt templates, a creativity (temperature) slider, tone and length options, and plain text, Markdown, or bullet point formatting.

## Features

- Four ready-to-use writing templates
- OpenAI and Gemini provider selection
- Editable model name and temperature control
- Tone, length, and output format controls
- Download generated drafts as Markdown
- API keys loaded from environment variables (never put keys in source code)

## Setup

1. Install Python 3.10 or newer.
2. Open a terminal in this project folder and create a virtual environment:

   ```bash
   python -m venv .venv
   ```

3. Activate it:

   **Windows PowerShell**

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

   **macOS / Linux**

   ```bash
   source .venv/bin/activate
   ```

4. Install the packages:

   ```bash
   pip install -r requirements.txt
   ```

5. Copy `.env.example` to `.env`, then add your API key for the provider you choose:

   ```env
   OPENAI_API_KEY=your_openai_key
   GEMINI_API_KEY=your_gemini_key
   ```

   You only need to set one key. Keep `.env` private and never commit it.

6. Start the app:

   ```bash
   streamlit run app.py
   ```

The app opens in your browser. API usage may incur charges according to your provider's account and plan.

## Project structure

```text
ai-writing-assistant/
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## How it works

The selected task chooses a prompt template. Your inputs and writing preferences are added to that prompt, then sent to the chosen provider's SDK. The API key is read from an environment variable by `python-dotenv` and is not included in the prompt or downloaded draft.
