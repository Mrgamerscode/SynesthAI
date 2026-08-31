"""
llm_client.py — 100% local Ollama backend.

Drops all Gemini / OpenAI dependencies.
Ollama runs inside Docker at http://ollama:11434 (configurable via OLLAMA_URL).
Default model: llama3.2  (configurable via OLLAMA_MODEL).

Public API:
    call_llm(system, user, max_tokens)  -> str
    call_llm_json(system, user, max_tokens) -> dict
    llm_available()  -> bool
"""
import os
import json
import time
import requests

OLLAMA_URL   = os.environ.get("OLLAMA_URL",   "http://ollama:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2")
_TIMEOUT     = int(os.environ.get("OLLAMA_TIMEOUT", "300"))
# Extend context window to 8192 so large prompts have room to generate output.
# llama3.2 natively supports up to 131k; 8192 costs ~2x KV-cache vs 4096.
_NUM_CTX     = int(os.environ.get("OLLAMA_NUM_CTX", "8192"))


# ── Health / availability ─────────────────────────────────────────────────────

def llm_available() -> bool:
    """True if Ollama is reachable and the target model is loaded."""
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        if r.status_code != 200:
            return False
        tags = r.json().get("models", [])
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


# ── JSON repair ───────────────────────────────────────────────────────────────

def _repair_json(text: str) -> str:
    """
    Attempt to close truncated JSON produced when the LLM hits its token limit.
    Walks backwards from the end of the text, dropping partial tokens until
    the unclosed brackets/braces can be balanced and the result parses.
    """
    text = text.strip()
    # Fast path – already valid
    try:
        json.loads(text)
        return text
    except json.JSONDecodeError:
        pass

    def _closes(candidate: str) -> str | None:
        """Return closing characters needed to balance candidate, or None if in string."""
        stack = []
        in_str = False
        escape = False
        for ch in candidate:
            if escape:
                escape = False
                continue
            if ch == '\\' and in_str:
                escape = True
                continue
            if ch == '"':
                in_str = not in_str
                continue
            if in_str:
                continue
            if ch == '[':
                stack.append(']')
            elif ch == '{':
                stack.append('}')
            elif ch in (']', '}') and stack:
                stack.pop()
        if in_str:
            return None  # Still inside a string — can't repair here
        return ''.join(reversed(stack))

    # Try increasingly aggressive truncation (max 200 chars stripped)
    for cut in range(len(text), max(0, len(text) - 200), -1):
        candidate = text[:cut].rstrip(',').rstrip()
        closing = _closes(candidate)
        if closing is None:
            continue  # In mid-string – keep stripping
        repaired = candidate + closing
        try:
            json.loads(repaired)
            return repaired
        except json.JSONDecodeError:
            continue

    return text  # Give up – return original for outer error handling


# ── Core call ─────────────────────────────────────────────────────────────────

def call_llm(system_prompt: str, user_content: str, max_tokens: int = 2048) -> str:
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
        "format":  "json",
        "options": {
            "temperature": 0.7,
            "num_predict": max_tokens,
            "num_ctx":     _NUM_CTX,    # 8192 by default — gives headroom for large prompts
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
        # Log truncation warning so it's visible in container logs
        if data.get("done_reason") == "length":
            print(f"[llm_client] WARNING: response was truncated (hit num_predict={max_tokens}). "
                  "JSON repair will be attempted.", flush=True)
        return content
    except requests.exceptions.ConnectionError:
        raise RuntimeError(
            f"Cannot reach Ollama at {OLLAMA_URL}. "
            "Is the ollama service running? Run: docker compose up ollama"
        )
    except requests.exceptions.Timeout:
        raise RuntimeError(
            f"Ollama timed out after {_TIMEOUT}s. "
            "Try a smaller model or increase OLLAMA_TIMEOUT."
        )
    except Exception as e:
        raise RuntimeError(f"Ollama error: {e}")


def call_llm_json(system_prompt: str, user_content: str, max_tokens: int = 2048) -> dict:
    """Call Ollama and parse the response as JSON.
    
    On a parse failure, attempts to repair truncated JSON before giving up.
    Returns {} only if both the parse and repair fail.
    """
    try:
        raw = call_llm(system_prompt, user_content, max_tokens=max_tokens)
        try:
            return json.loads(raw)
        except json.JSONDecodeError as e:
            print(f"[llm_client] JSON parse error: {e} — attempting repair", flush=True)
            repaired = _repair_json(raw)
            try:
                result = json.loads(repaired)
                added  = len(repaired) - len(raw.strip())
                print(f"[llm_client] JSON repair succeeded (+{added} chars closing brackets)",
                      flush=True)
                return result
            except json.JSONDecodeError as e2:
                print(f"[llm_client] JSON repair failed ({e2}) — returning {{}}", flush=True)
                return {}
    except RuntimeError as e:
        print(f"[llm_client] {e}", flush=True)
        return {}
