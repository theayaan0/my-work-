"""Launch the Gradio research assistant with python app.py."""
import os

import gradio as gr
from dotenv import load_dotenv
from openai import OpenAIError
from requests import RequestException

from agents import run_research

load_dotenv()


def research(question: str, limit: int, progress=gr.Progress()):
    question = question.strip()
    if not question:
        raise gr.Error("Enter a research question first.")
    if len(question) > 1000:
        raise gr.Error("Please keep the question under 1,000 characters.")
    search_key = os.getenv("TAVILY_API_KEY", "").strip()
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not search_key or not openai_key:
        raise gr.Error("Set TAVILY_API_KEY and OPENAI_API_KEY in your .env file, then restart the app.")
    try:
        return run_research(
            question, int(limit), search_key, openai_key,
            os.getenv("OPENAI_MODEL", "gpt-4o-mini"), progress,
        )
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc
    except (RequestException, OpenAIError) as exc:
        raise gr.Error("A search or model request failed. Check your API keys, quota, and connection.") from exc


with gr.Blocks(title="Research Desk") as demo:
    gr.Markdown("# Research Desk\nSearch the web, summarize evidence, and create a cited research report.")
    question = gr.Textbox(
        label="Research question",
        placeholder="What are the main benefits and limitations of solar energy storage?",
        lines=3,
    )
    limit = gr.Slider(3, 10, value=5, step=1, label="Number of web sources")
    submit = gr.Button("Generate research report", variant="primary")
    report = gr.Markdown(label="Research report")
    sources = gr.Markdown(label="Web sources")
    submit.click(research, inputs=[question, limit], outputs=[report, sources])

if __name__ == "__main__":
    demo.queue().launch()
