#!/usr/bin/env python3
"""
patch_timeout.py — Inject OLLAMA_TIMEOUT=360 into docker-compose.yml for sync_agent.

This is faster than patching Python source because it only needs a restart,
not a full rebuild.

Run from the repo root:
    python3 patch_timeout.py

Then restart just the sync_agent:
    docker compose restart sync_agent

If the environment variable approach doesn’t work (llm_client.py reads a
hardcoded value), the script also patches llm_client.py directly.
"""

import sys
import re
import os

# ══════════════════════════════════════════════════════════════
# 1. Patch docker-compose.yml  (preferred — no rebuild needed)
# ══════════════════════════════════════════════════════════════

COMPOSE = "docker-compose.yml"

try:
    with open(COMPOSE, encoding="utf-8") as f:
        compose_src = f.read()
except FileNotFoundError:
    # Some repos use docker-compose.yaml
    try:
        COMPOSE = "docker-compose.yaml"
        with open(COMPOSE, encoding="utf-8") as f:
            compose_src = f.read()
    except FileNotFoundError:
        print("WARNING: docker-compose.yml not found — skipping compose patch.")
        compose_src = None

if compose_src is not None:
    if "OLLAMA_TIMEOUT" in compose_src:
        # Already set — update the value
        new_compose = re.sub(
            r"(OLLAMA_TIMEOUT\s*[:=]\s*)\d+",
            r"\g<1>360",
            compose_src,
        )
        if new_compose != compose_src:
            with open(COMPOSE, "w", encoding="utf-8") as f:
                f.write(new_compose)
            print(f"OK  {COMPOSE}: updated OLLAMA_TIMEOUT to 360")
        else:
            print(f"OK  {COMPOSE}: OLLAMA_TIMEOUT already set correctly")
    else:
        # Need to inject it into the sync_agent service environment block.
        # Strategy: find `sync_agent:` section and add environment key.
        # We look for an existing `environment:` block under sync_agent, or add one.
        lines = compose_src.splitlines(keepends=True)
        new_lines = []
        in_sync = False
        sync_indent = ""
        env_inserted = False
        in_env = False
        env_indent = ""
        i = 0
        while i < len(lines):
            line = lines[i]
            stripped = line.lstrip()
            indent = line[:len(line) - len(stripped)]

            # Detect sync_agent service
            if re.match(r'\s*sync_agent\s*:', line):
                in_sync = True
                sync_indent = indent

            # Detect end of sync_agent block (another top-level service)
            if in_sync and indent <= sync_indent and stripped and not line.strip().startswith('sync_agent'):
                # Check it’s a sibling service, not a sub-key
                if len(indent) <= len(sync_indent) and re.match(r'\s*\w', line) and not stripped.startswith('#'):
                    # New top-level key — we’ve left sync_agent
                    if not env_inserted:
                        # inject before this line
                        env_base = sync_indent + "  "
                        new_lines.append(env_base + "environment:\n")
                        new_lines.append(env_base + "  - OLLAMA_TIMEOUT=360\n")
                        env_inserted = True
                    in_sync = False

            # Detect existing environment block inside sync_agent
            if in_sync and re.match(r'\s*environment\s*:', line):
                in_env = True
                env_indent = indent
                new_lines.append(line)
                i += 1
                # Append our key right after `environment:`
                new_lines.append(env_indent + "  - OLLAMA_TIMEOUT=360\n")
                env_inserted = True
                continue

            new_lines.append(line)
            i += 1

        if not env_inserted:
            # sync_agent was last block — append
            env_base = sync_indent + "  "
            new_lines.append(env_base + "environment:\n")
            new_lines.append(env_base + "  - OLLAMA_TIMEOUT=360\n")
            env_inserted = True

        new_compose = "".join(new_lines)
        with open(COMPOSE, "w", encoding="utf-8") as f:
            f.write(new_compose)
        print(f"OK  {COMPOSE}: injected OLLAMA_TIMEOUT=360 into sync_agent environment")

# ══════════════════════════════════════════════════════════════
# 2. Also patch llm_client.py directly (handles hardcoded values)
# ══════════════════════════════════════════════════════════════

LLC = "services/sync_agent/llm_client.py"

for enc in ("utf-8", "cp1252", "latin-1"):
    try:
        with open(LLC, encoding=enc) as f:
            llc_src = f.read()
        llc_enc = enc
        break
    except (FileNotFoundError, UnicodeDecodeError) as e:
        if isinstance(e, FileNotFoundError):
            print(f"WARNING: {LLC} not found — skipping source patch.")
            llc_src = None
            llc_enc = None
            break
        llc_src = None
        llc_enc = None

if llc_src is not None:
    # Replace any integer timeout value of 180 that follows timeout-related keywords
    patched = re.sub(
        r'(OLLAMA_TIMEOUT[^=]+=\s*int\([^,)]*,\s*)180\b',
        r'\g<1>360',
        llc_src,
    )
    # Broader fallback: any os.environ.get('OLLAMA_TIMEOUT', 180)
    patched = re.sub(
        r"(os\.environ\.get\(['\"]OLLAMA_TIMEOUT['\"],\s*)180\b",
        r"\g<1>360",
        patched,
    )
    # Hardcoded timeout=180
    patched = re.sub(
        r"(timeout\s*=\s*)180\b",
        r"\g<1>360",
        patched,
    )
    # OLLAMA_TIMEOUT = 180
    patched = re.sub(
        r"(OLLAMA_TIMEOUT\s*=\s*)180\b",
        r"\g<1>360",
        patched,
    )

    if patched != llc_src:
        with open(LLC, "w", encoding=llc_enc) as f:
            f.write(patched)
        print(f"OK  {LLC}: replaced 180s timeout(s) with 360s")
    else:
        print(f"NOTE: {LLC}: no 180s timeout literal found (may be env-var-only)")

print()
print("Steps to apply:")
print("  docker compose restart sync_agent")
print()
print("If OLLAMA_TIMEOUT is still not picked up after restart, run:")
print("  docker compose up --build sync_agent -d")
