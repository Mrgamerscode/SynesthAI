#!/usr/bin/env python3
"""
patch_renderer2.py — Fix the broken f-string on line 316 of renderer.py.

The bug: `f"[{last_label]tpad..."` is missing the closing `}` after
`last_label`, causing SyntaxError: f-string: unmatched ']'

Run from the repo root:
    python3 patch_renderer2.py

Then rebuild + restart:
    docker compose build renderer
    docker compose up -d renderer
"""

import sys

TARGET = "services/renderer/renderer.py"

# Exact broken block as it appears in the file (last_label] missing closing })
OLD = (
    '    filter_parts.append(\n'
    '        f"[{last_label]tpad=stop_mode=clone:stop_duration={total_duration + 1.0:.4f}[_vpad]"\n'
    '    )'
)

# Replacement: use .format() so no f-string bracket ambiguity
NEW = (
    '    _tpad_f = "[{}]tpad=stop_mode=clone:stop_duration={:.4f}[_vpad]".format(\n'
    '        last_label, total_duration + 1.0)\n'
    '    filter_parts.append(_tpad_f)'
)

for enc in ("utf-8", "cp1252", "latin-1"):
    try:
        with open(TARGET, encoding=enc) as f:
            src = f.read()
        file_enc = enc
        break
    except (UnicodeDecodeError, FileNotFoundError) as e:
        if isinstance(e, FileNotFoundError):
            print(f"ERROR: {TARGET} not found. Run from the repo root.")
            sys.exit(1)
        file_enc = None
        src = None

if src is None:
    print("ERROR: Could not read renderer.py with any known encoding.")
    sys.exit(1)

print(f"Read {TARGET} ({file_enc})")

if OLD in src:
    src = src.replace(OLD, NEW, 1)
    with open(TARGET, "w", encoding=file_enc) as f:
        f.write(src)
    print("OK  Patched: broken f-string replaced with .format() call")
    print()
    print("Next steps:")
    print("  docker compose build renderer")
    print("  docker compose up -d renderer")
else:
    print("SKIPPED: exact anchor not found.")
    print()
    print("Check line 316 of renderer.py manually.")
    print("It should contain:  f\"[{last_label]tpad   (note: missing } after last_label)")
    print("Replace lines 315-317 with:")
    print()
    print('    _tpad_f = "[{}]tpad=stop_mode=clone:stop_duration={:.4f}[_vpad]".format(')
    print('        last_label, total_duration + 1.0)')
    print('    filter_parts.append(_tpad_f)')
    sys.exit(1)
