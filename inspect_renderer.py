#!/usr/bin/env python3
"""Print lines 305-330 of renderer.py so we can see the exact content."""

for enc in ("utf-8", "cp1252", "latin-1"):
    try:
        with open("services/renderer/renderer.py", encoding=enc) as f:
            lines = f.readlines()
        print(f"Encoding: {enc}")
        break
    except UnicodeDecodeError:
        continue

start = max(0, 305 - 1)
end   = min(len(lines), 335)
print(f"Lines {start+1}–{end}:")
for i, line in enumerate(lines[start:end], start=start+1):
    print(f"{i:4d}: {line}", end="")

# Also search for any tpad line
print("\n--- tpad occurrences ---")
for i, line in enumerate(lines, 1):
    if "tpad" in line:
        print(f"{i:4d}: {line}", end="")
