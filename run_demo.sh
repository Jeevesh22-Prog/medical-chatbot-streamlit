#!/usr/bin/env bash
# One-command demo launcher (macOS / Linux)
cd "$(dirname "$0")"
[ -d .venv ] || python3 -m venv .venv
. .venv/bin/activate
pip install -q -r requirements.txt
[ -n "$GEMINI_API_KEY$OPENAI_API_KEY" ] || echo "Tip: get a free Gemini key at https://aistudio.google.com/apikey and paste it in the sidebar."
mkdir -p ~/.streamlit; [ -f ~/.streamlit/credentials.toml ] || printf '[general]\nemail = ""\n' > ~/.streamlit/credentials.toml
streamlit run app.py --browser.gatherUsageStats false
