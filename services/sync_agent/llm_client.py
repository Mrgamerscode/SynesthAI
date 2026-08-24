import os
import json

# ── Provider selection ──────────────────────────────────────────────────────
# Priority: GEMINI_API_KEY > OPENAI_API_KEY
# Set either in your .env file.

GEMINI_MODEL = "gemini-1.5-flash"   # fast + free tier available
OPENAI_MODEL = "gpt-4o-mini"        # fast + cheap

# Lazy clients
_openai_client = None
_gemini_model = None


def _provider() -> str:
    """Returns 'gemini', 'openai', or 'none'."""
    if os.environ.get("GEMINI_API_KEY", "").strip():
        return "gemini"
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if key and key.startswith("sk-"):
        return "openai"
    return "none"


def _get_gemini():
    global _gemini_model
    if _gemini_model is None:
        import google.generativeai as genai
        genai.configure(api_key=os.environ.get("GEMINI_API_KEY"))
        _gemini_model = genai.GenerativeModel(
            model_name=GEMINI_MODEL,
            generation_config={"response_mime_type": "application/json"},
        )
    return _gemini_model


def _get_openai():
    global _openai_client
    if _openai_client is None:
        from openai import OpenAI
        _openai_client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY", ""))
    return _openai_client


# ── Public interface ──────────────────────────────────────────────────────────

def call_llm(system_prompt: str, user_content: str) -> str:
    """Call the available LLM provider. Returns raw text response."""
    provider = _provider()
    if provider == "gemini":
        return _call_gemini(system_prompt, user_content)
    elif provider == "openai":
        return _call_openai(system_prompt, user_content)
    else:
        raise RuntimeError(
            "No LLM provider configured. "
            "Set GEMINI_API_KEY or OPENAI_API_KEY in your .env file."
        )


def call_llm_json(system_prompt: str, user_content: str) -> dict:
    """Call LLM and parse response as JSON. Returns {} on parse failure."""
    raw = call_llm(system_prompt, user_content)
    try:
        return json.loads(raw)
    except json.JSONDecodeError as e:
        print(f"[sync_agent] JSON parse error: {e}\nRaw: {raw[:300]}")
        return {}


def llm_available() -> bool:
    """Returns True if any LLM provider is configured."""
    return _provider() != "none"


# ── Provider implementations ───────────────────────────────────────────────────

def _call_gemini(system_prompt: str, user_content: str) -> str:
    model = _get_gemini()
    # Gemini combines system + user into a single prompt
    combined = f"{system_prompt}\n\n{user_content}"
    response = model.generate_content(combined)
    return response.text


def _call_openai(system_prompt: str, user_content: str) -> str:
    client = _get_openai()
    response = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        temperature=0.7,
        response_format={"type": "json_object"},
    )
    return response.choices[0].message.content
