#!/usr/bin/env python3
"""
patch_all.py — Fix both outstanding bugs in one shot.

Fix A: renderer.py  — clamp negative clip durations instead of skipping them
        (segments with start-offset > clip-file-duration caused 4 segments to
        be dropped, leaving only ~20s of video while the 106s audio played on).

Fix B: llm_client.py — raise Ollama timeout from 180 s to 360 s
        (3B on CPU needs ~2.5 min per stage; 180 s is not enough).

Fix C: docker-compose.yml — also inject OLLAMA_TIMEOUT=360 as env var for
        sync_agent so the change survives rebuilds.

Run from the repo root:
    python3 patch_all.py

Then restart (no rebuild needed for B and C; A requires rebuild):
    docker compose build renderer sync_agent
    docker compose up -d
"""

import sys, re

def read_file(path):
    for enc in ("utf-8", "cp1252", "latin-1"):
        try:
            with open(path, encoding=enc) as f:
                return f.read(), enc
        except FileNotFoundError:
            print(f"ERROR: {path} not found — run from repo root.")
            sys.exit(1)
        except UnicodeDecodeError:
            continue
    print(f"ERROR: could not decode {path}")
    sys.exit(1)

def write_file(path, content, enc):
    with open(path, "w", encoding=enc) as f:
        f.write(content)

# ════════════════════════════════════════════════════════════════════
# FIX A — renderer.py: clamp instead of skip on negative clip duration
# ════════════════════════════════════════════════════════════════════

RENDERER = "services/renderer/renderer.py"
print(f"\n── Fix A: {RENDERER} ──")

src, enc = read_file(RENDERER)

# Show the tpad line so we know whether Fix-2 from patch_renderer2.py landed
for i, line in enumerate(src.splitlines(), 1):
    if "tpad" in line and "last_label" in line:
        print(f"  tpad line {i}: {line.strip()}")

# Find the block that raises / warns on negative duration and skips the segment.
# Common patterns:
#   if clip_duration <= 0:  (or < 0, or == 0)
#       logger.warning / warnings.warn / print
#       continue
#
# We replace the skip with a clamp.

NEG_DURATION_PAT = re.compile(
    r"([ \t]+)(if\s+clip_duration\s*(?:<=|<)\s*0\s*:\n"
    r"[ \t]+(?:logger\.warning|warnings\.warn|print)\([^\n]+\)\n"
    r"[ \t]+)continue",
    re.MULTILINE,
)

def clamp_replacement(m):
    indent = m.group(1)
    header = m.group(2)
    clamp = (
        f"{indent}    # Clamp: use whatever is left in the file rather than skipping\n"
        f"{indent}    clip_duration = max(0.1, file_duration - start_offset)\n"
        f"{indent}    start_offset = max(0.0, file_duration - clip_duration)"
    )
    return f"{indent}{header}{clamp}"

new_src = NEG_DURATION_PAT.sub(clamp_replacement, src)

# Broader fallback: target the warning line + continue directly
if new_src == src:
    NEG_WARN_PAT = re.compile(
        r'([ \t]+logger\.warning\(f?["\'](?:segment \{[^}]+\} )?error: Invalid clip duration[^\n]+\n'
        r'[ \t]+)continue',
        re.MULTILINE,
    )
    def warn_clamp(m):
        indent_warn = re.match(r'([ \t]+)', m.group(1)).group(1)
        return (
            m.group(1) +
            f"{indent_warn}# Clamp instead of skip\n"
            f"{indent_warn}clip_duration = max(0.1, file_duration - start_offset)\n"
            f"{indent_warn}start_offset  = max(0.0, file_duration - clip_duration)"
        )
    new_src = NEG_WARN_PAT.sub(warn_clamp, src)

if new_src != src:
    write_file(RENDERER, new_src, enc)
    print("  OK  negative-duration clamp applied")
else:
    print("  NOTE: negative-duration pattern not found — showing lines with 'clip_duration' for manual inspection:")
    for i, line in enumerate(src.splitlines(), 1):
        if "clip_duration" in line:
            print(f"    {i:4d}: {line}")
    print()
    print("  Manual fix: in renderer.py find the 'Invalid clip duration' block and")
    print("  replace 'continue' with:")
    print("      clip_duration = max(0.1, file_duration - start_offset)")
    print("      start_offset  = max(0.0, file_duration - clip_duration)")

# ════════════════════════════════════════════════════════════════════
# FIX B — llm_client.py: raise timeout to 360 s
# ════════════════════════════════════════════════════════════════════

LLC_PATHS = [
    "services/sync_agent/llm_client.py",
    "services/sync/llm_client.py",
    "sync_agent/llm_client.py",
]
llc_path = None
for p in LLC_PATHS:
    try:
        open(p)
        llc_path = p
        break
    except FileNotFoundError:
        pass

print(f"\n── Fix B: llm_client.py (timeout) ──")
if llc_path is None:
    print("  WARNING: llm_client.py not found in expected locations; skipping.")
else:
    llc_src, llc_enc = read_file(llc_path)

    # Show all timeout-related lines so we know what we're patching
    print(f"  File: {llc_path} ({llc_enc})")
    print("  Lines containing 'timeout' or '180':")
    for i, line in enumerate(llc_src.splitlines(), 1):
        if "timeout" in line.lower() or "180" in line:
            print(f"    {i:4d}: {line}")

    # Replace 180 → 360 in all timeout-related contexts
    new_llc = re.sub(
        r'(os\.environ\.get\(["\']OLLAMA_TIMEOUT["\'],\s*)180(\))',
        r'\g<1>360\2', llc_src)
    new_llc = re.sub(
        r'(OLLAMA_TIMEOUT\s*=\s*int\([^,)]*,\s*)180(\))',
        r'\g<1>360\2', new_llc)
    new_llc = re.sub(
        r'(OLLAMA_TIMEOUT\s*=\s*)180\b',
        r'\g<1>360', new_llc)
    new_llc = re.sub(
        r'(timeout\s*=\s*)180\b',
        r'\g<1>360', new_llc)
    # Match f-string in warning message so the printed number updates too
    new_llc = re.sub(
        r'(timed out after\s*)180(s)',
        r'\g<1>360\2', new_llc)

    if new_llc != llc_src:
        write_file(llc_path, new_llc, llc_enc)
        print("  OK  180 → 360 applied")
    else:
        print("  NOTE: no 180 literal found in llm_client.py — timeout is likely")
        print("        read from OLLAMA_TIMEOUT env var with a different default.")
        print("        Fix C (docker-compose env var) should be enough.")

# ════════════════════════════════════════════════════════════════════
# FIX C — docker-compose.yml: OLLAMA_TIMEOUT=360 env var for sync_agent
# ════════════════════════════════════════════════════════════════════

print("\n── Fix C: docker-compose.yml ──")

for fname in ("docker-compose.yml", "docker-compose.yaml"):
    try:
        compose_src, compose_enc = read_file(fname)
        break
    except SystemExit:
        compose_src = None
        continue
else:
    compose_src = None

if compose_src is None:
    print("  WARNING: docker-compose.yml not found; skipping.")
else:
    print(f"  File: {fname} ({compose_enc})")

    # If OLLAMA_TIMEOUT already present anywhere, just update value
    if "OLLAMA_TIMEOUT" in compose_src:
        new_compose = re.sub(
            r'(OLLAMA_TIMEOUT\s*[=:]\s*)\d+',
            r'\g<1>360',
            compose_src,
        )
        if new_compose != compose_src:
            write_file(fname, new_compose, compose_enc)
            print("  OK  updated existing OLLAMA_TIMEOUT to 360")
        else:
            print("  OK  OLLAMA_TIMEOUT=360 already set")
    else:
        # Inject into sync_agent service block.
        # Find the sync_agent: line, then find or insert environment: block.
        lines = compose_src.splitlines(keepends=True)
        new_lines = []
        state = "scanning"   # scanning | in_sync | in_env
        sync_indent = ""
        inserted = False

        i = 0
        while i < len(lines):
            line = lines[i]
            stripped = line.strip()
            curr_indent = len(line) - len(line.lstrip())

            if state == "scanning":
                new_lines.append(line)
                if re.match(r'\s*sync_agent\s*:', line):
                    state = "in_sync"
                    sync_indent = curr_indent

            elif state == "in_sync":
                # Detect leaving sync_agent block
                if stripped and curr_indent <= sync_indent and not line.strip().startswith('#'):
                    # Back at root — inject environment block before this line
                    if not inserted:
                        pad = " " * (sync_indent + 2)
                        new_lines.append(f"{pad}environment:\n")
                        new_lines.append(f"{pad}  - OLLAMA_TIMEOUT=360\n")
                        inserted = True
                    state = "scanning"
                    new_lines.append(line)
                elif re.match(r'\s*environment\s*:', line):
                    # Found existing environment block
                    state = "in_env"
                    new_lines.append(line)
                    pad = " " * (curr_indent + 2)
                    new_lines.append(f"{pad}- OLLAMA_TIMEOUT=360\n")
                    inserted = True
                else:
                    new_lines.append(line)

            elif state == "in_env":
                new_lines.append(line)
                # Done with env block when indent drops back
                if stripped and curr_indent <= sync_indent + 2 and not stripped.startswith('-'):
                    state = "in_sync"

            i += 1

        if not inserted:
            # sync_agent was the last block
            pad = " " * (sync_indent + 2)
            new_lines.append(f"{pad}environment:\n")
            new_lines.append(f"{pad}  - OLLAMA_TIMEOUT=360\n")
            inserted = True

        write_file(fname, "".join(new_lines), compose_enc)
        print("  OK  injected OLLAMA_TIMEOUT=360 into sync_agent environment")

print()
print("="*60)
print("Done. Next steps:")
print("  docker compose build renderer sync_agent")
print("  docker compose up -d")
print("="*60)
