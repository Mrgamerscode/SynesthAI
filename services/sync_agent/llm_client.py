"""
llm_client.py — 100% local Ollama backend.

Drops all Gemini / OpenAI dependencies.
Ollama runs inside Docker at http://ollama:11434 (configurable via OLLAMA_URL).
Default model: llama3.2  (configurable via OLLAMA_MODEL).

Public API (unchanged so syncer.py needs no edits):
    call_llm(system, user)  -> str
    call_llm_json(system, user) -> dict
    llm_available()  -> bool
"""
import os
import json
import time
import requests

OLLAMA_URL   = os.environ.get("OLLAMA_URL",   "http://ollama:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2")
_TIMEOUT     = int(os.environ.get("OLLAMA_TIMEOUT", "360"))


# ── Health / availability ─────────────────────────────────────────────────────

def llm_available() -> bool:
    """True if Ollama is reachable and the target model is loaded."""
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        if r.status_code != 200:
            return False
        tags = r.json().get("models", [])
        # Accept if any model name starts with the configured model name
        return any(m.get("name", "").startswith(OLLAMA_MODEL) for m in tags)
    except Exception:
        return False


def wait_for_ollama(retries: int = 20, delay: float = 3.0) -> bool:
    """Block until Ollama is healthy or we exhaust retries."""
    for i in range(retries):
        try:
            r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
            if r.status_code == 200:
                print("[llm_client] Ollama is up.", flush=True)
                return True
        except Exception:
            pass
        print(f"[llm_client] Waiting for Ollama ({i+1}/{retries})...", flush=True)
        time.sleep(delay)
    print("[llm_client] Ollama did not become available.", flush=True)
    return False


# ── Core call ─────────────────────────────────────────────────────────────────

def call_llm(system_prompt: str, user_content: str, max_tokens: int = 4096) -> str:
    """
    Call Ollama chat endpoint.
    Returns raw JSON string (Ollama is always asked for JSON output).
    Raises RuntimeError if Ollama is unreachable.
    """
    payload = {
        "model":   OLLAMA_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_content},
        ],
        "stream":  False,
        "format":  "json",          # enforce JSON output mode
        "options": {
            "temperature":   0.7,
            "num_predict":   max_tokens,
        },
    }
    try:
        resp = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json=payload,
            timeout=_TIMEOUT,
        )
        resp.raise_for_status()
        data    = resp.json()
        content = data["message"]["content"]
        return content
    except requests.exceptions.ConnectionError:
        raise RuntimeError(
            f"Cannot reach Ollama at {OLLAMA_URL}. "
            "Is the ollama service running? Run: docker compose up ollama"
        )
    except requests.exceptions.Timeout:
        raise RuntimeError(
            f"Ollama timed out after {_TIMEOUT}s. "
            "Try a smaller model (OLLAMA_MODEL=llama3.2) or increase OLLAMA_TIMEOUT."
        )
    except Exception as e:
        raise RuntimeError(f"Ollama error: {e}")


def call_llm_json(system_prompt: str, user_content: str, max_tokens: int = 4096) -> dict:
    """Call Ollama and parse the response as JSON. Returns {} on parse failure."""
    try:
        raw = call_llm(system_prompt, user_content, max_tokens=max_tokens)
        return json.loads(raw)
    except json.JSONDecodeError as e:
        print(f"[llm_client] JSON parse error: {e}", flush=True)
        return {}
    except RuntimeError as e:
        print(f"[llm_client] {e}", flush=True)
        return {}
