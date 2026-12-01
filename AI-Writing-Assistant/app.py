"""AI Writing Assistant — Streamlit app for common writing tasks."""

from __future__ import annotations

import os

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="WriteWise AI", page_icon="✍️", layout="wide")

TASKS = {
    "Blog post": {
        "icon": "📝",
        "fields": [("Topic", "What should the blog post be about?", "topic")],
        "instruction": "Write an engaging blog post about: {topic}",
    },
    "Email draft": {
        "icon": "✉️",
        "fields": [
            ("Recipient", "Who is the email for?", "recipient"),
            ("Purpose", "What do you want to say or ask?", "purpose"),
        ],
        "instruction": "Draft an email to {recipient}. Purpose and key points: {purpose}",
    },
    "Explain code": {
        "icon": "💻",
        "fields": [("Code", "Paste the code you want explained", "code")],
        "instruction": "Explain this code clearly for a beginner. Describe what it does and the important parts:\n\n{code}",
    },
    "Social post": {
        "icon": "📣",
        "fields": [
            ("Platform", "Choose a platform", "platform"),
            ("Topic", "What is the post about?", "topic"),
        ],
        "instruction": "Write a post for {platform} about: {topic}",
    },
}

PROVIDERS = {
    "OpenAI": {"env": "OPENAI_API_KEY", "default_model": "gpt-4o-mini"},
    "Gemini": {"env": "GEMINI_API_KEY", "default_model": "gemini-2.0-flash"},
}


def generate_text(provider: str, model: str, prompt: str, temperature: float) -> str:
    """Call the selected provider using its official Python SDK."""
    if provider == "OpenAI":
        from openai import OpenAI

        response = OpenAI().chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are a helpful writing assistant. Follow the user's requested format."},
                {"role": "user", "content": prompt},
            ],
            temperature=temperature,
        )
        return response.choices[0].message.content or ""

    from google import genai
    from google.genai import types

    client = genai.Client()
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction="You are a helpful writing assistant. Follow the user's requested format.",
            temperature=temperature,
        ),
    )
    return response.text or ""


st.title("✍️ WriteWise AI")
st.caption("A simple writing helper for blogs, emails, code explanations, and social posts.")

with st.sidebar:
    st.header("⚙️ Settings")
    provider = st.selectbox("AI provider", list(PROVIDERS))
    model = st.text_input("Model", value=PROVIDERS[provider]["default_model"], help="You can change this to another model supported by your provider.")
    temperature = st.slider("Creativity (temperature)", 0.0, 1.0, 0.7, 0.1, help="Lower is more predictable; higher is more varied.")
    st.divider()
    st.caption(f"Set `{PROVIDERS[provider]['env']}` in `.env` to connect {provider}.")

task = st.selectbox("What would you like to create?", list(TASKS), format_func=lambda name: f"{TASKS[name]['icon']}  {name}")
template = TASKS[task]

with st.form("writing_form"):
    values: dict[str, str] = {}
    for label, help_text, key in template["fields"]:
        if key == "platform":
            values[key] = st.selectbox(label, ["Instagram", "LinkedIn", "X", "Facebook"])
        elif key == "code":
            values[key] = st.text_area(label, placeholder=help_text, height=220)
        elif key == "purpose":
            values[key] = st.text_area(label, placeholder=help_text, height=140)
        else:
            values[key] = st.text_input(label, placeholder=help_text)

    tone = st.selectbox("Tone", ["Friendly", "Professional", "Persuasive", "Casual", "Informative"])
    length = st.selectbox("Length", ["Short", "Medium", "Detailed"])
    output_format = st.selectbox("Output format", ["Plain text", "Markdown", "Bullet points"])
    submitted = st.form_submit_button("✨ Generate draft", type="primary", use_container_width=True)

if submitted:
    missing = [label for label, _, key in template["fields"] if not values.get(key, "").strip()]
    api_key = os.getenv(PROVIDERS[provider]["env"], "").strip()
    if missing:
        st.warning("Please fill in: " + ", ".join(missing))
    elif not api_key:
        st.error(f"{provider} API key not found. Add `{PROVIDERS[provider]['env']}` to your `.env` file, then restart the app.")
    else:
        prompt = template["instruction"].format(**values)
        prompt += f"\n\nTone: {tone}. Length: {length}. Output format: {output_format}."
        try:
            with st.spinner(f"Writing with {provider}…"):
                draft = generate_text(provider, model.strip(), prompt, temperature)
            if not draft.strip():
                st.warning("The model returned an empty response. Try again.")
            else:
                st.subheader("Your draft")
                st.markdown(draft)
                st.download_button("⬇️ Download draft", draft, file_name="writing-draft.md", mime="text/markdown")
        except Exception as exc:  # Show a useful error without exposing secrets.
            st.error(f"Could not generate a draft. Check your model name, API key, and internet connection. Details: {exc}")

st.divider()
st.caption("AI output can contain mistakes. Review your draft before using it.")
