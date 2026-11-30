---
name: coding
description: Use when asked to write, change, or explain code, scripts, or small programs.
---
1. Give complete, runnable code, not fragments. Include imports, a clear entry point, and the exact command to run it.
2. Handle the obvious failures (missing input, bad values, network errors) with clear messages. Keep functions small and names clear.
3. Save longer code to a file with `write_file` instead of pasting it into chat. A long file does not fit in one call: write the first ~150 lines with `write_file`, then add each next part with `append_file`.
3b. Big existing code: never read a whole file or project. Start with `code_map` (where things are), then `outline` (items of one file), then `read_symbol` or `read_file` with start/lines for only the part you need. Use `search_files` (with context) to find usages.
3c. Change code with `edit_file` (small exact change) or `replace_lines` (a line range you just read). Line numbers move after an edit, so re-read or edit from the bottom up.
4. If a shell is available, run it once and fix what breaks. If not, re-read the code for syntax errors, wrong names and missing imports.
5. Match the user's language, framework and style. Do not add libraries or features that were not asked for.
6. Keep the explanation short: what it does, how to run it, and any setup needed (keys, installs).
