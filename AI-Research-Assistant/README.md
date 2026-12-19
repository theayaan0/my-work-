# AI Research Assistant

Research Desk is a Python multi-agent research assistant with a Gradio interface. It searches the web, summarizes the evidence, and writes a structured Markdown report with numbered source citations.

## Agents

- **SearchAgent** queries Tavily and collects source titles, URLs, and excerpts.
- **SummaryAgent** uses OpenAI to extract relevant findings and note gaps.
- **ReportAgent** uses the findings and sources to write an executive summary, key findings, limitations, and conclusion.

The app checks that citation numbers refer to retrieved sources. Review the linked pages to confirm that each claim is supported.

## Setup

Use Python 3.10 or newer.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

On macOS or Linux, activate with `source .venv/bin/activate` and copy the example with `cp .env.example .env`.

Add your OpenAI and Tavily API keys to `.env`. You can change `OPENAI_MODEL` to a model available to your account that supports chat completions. Keep `.env` private.

```bash
python app.py
```

Open the local Gradio URL printed in the terminal, enter a question, choose the number of sources, and generate the report. API calls may incur charges. Questions and retrieved excerpts are sent to the configured services.

## Project files

```text
AI-Research-Assistant/
├── app.py
├── agents.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

Search excerpts can be incomplete or inaccurate. The report uses the retrieved excerpts and does not independently verify the full pages.
