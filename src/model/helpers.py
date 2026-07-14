"""
model/helpers.py - Helper functions for the model module.
"""
import re
from typing import Optional

def clean_unnecessary_parentheses(program: str) -> str:
    if not program:
        return program
    chars = list(program)
    stack = []
    pairs = []
    for idx, char in enumerate(chars):
        if char == '(':
            stack.append(idx)
        elif char == ')':
            if stack:
                start_idx = stack.pop()
                pairs.append((start_idx, idx))
    to_delete = set()
    for start, end in pairs:
        prev_idx = start - 1
        while prev_idx >= 0 and chars[prev_idx].isspace():
            prev_idx -= 1
        is_func_call = False
        if prev_idx >= 0:
            c = chars[prev_idx]
            if c.isalnum() or c == '_':
                is_func_call = True
        if not is_func_call:
            to_delete.add(start)
            to_delete.add(end)
    cleaned = "".join(chars[i] for i in range(len(chars)) if i not in to_delete)
    cleaned = re.sub(r',\s*,', ', ', cleaned)
    cleaned = cleaned.strip().strip(',')
    return cleaned

def fix_bare_hashes(program: str) -> str:
    if not program:
        return program
    chars = list(program)
    step_count = 0
    i = 0
    while i < len(chars):
        if chars[i] == ')':
            step_count += 1
        elif chars[i] == '#':
            if i + 1 >= len(chars) or not chars[i + 1].isdigit():
                prev_step_idx = max(0, step_count - 1)
                replacement = str(prev_step_idx)
                chars.insert(i + 1, replacement)
                i += len(replacement)
        i += 1
    return "".join(chars)

def clean_and_fix_program(program: str) -> str:
    if not program:
        return program
    program = clean_unnecessary_parentheses(program)
    program = fix_bare_hashes(program)
    return program

def extract_answer(text: str) -> Optional[str]:
    """
    Extract the DSL program from a model's free-form CoT output.

    This function strictly enforces the `<think>...</think>{...}` format. It
    locates the JSON block immediately following the closing </think> tag,
    parses it, and extracts the value of the "Program syntax" key.

    Returns the program string on success, or None if parsing fails at any
    step.
    """
    if not text or "</think>" not in text:
        return None

    # Find the content immediately after the last </think> tag.
    try:
        content_after_think = text.rsplit("</think>", 1)[1].strip()
    except IndexError:
        return None

    # Find the first opening brace '{' to locate the start of the JSON.
    json_start = content_after_think.find("{")
    if json_start == -1:
        return None

    # Attempt to find the matching closing brace '}' to isolate the JSON object.
    # This is a simple heuristic; for deeply nested JSON, a more robust
    # parser would be needed, but this is sufficient for our 3-key schema.
    brace_level = 1
    json_end = -1
    for i in range(json_start + 1, len(content_after_think)):
        if content_after_think[i] == "{":
            brace_level += 1
        elif content_after_think[i] == "}":
            brace_level -= 1
        
        if brace_level == 0:
            json_end = i + 1
            break
            
    if json_end == -1:
        return None
        
    json_text = content_after_think[json_start:json_end]

    # Parse the JSON and extract the program.
    try:
        import json
        data = json.loads(json_text, strict=False)
        program = data.get("Program syntax")

        if program and isinstance(program, str):
            # Clean up potential markdown backticks or extra whitespace.
            cleaned_program = program.strip().strip("`").strip()
            return clean_and_fix_program(cleaned_program)
    except (json.JSONDecodeError, AttributeError):
        # Fail gracefully if JSON is malformed or program key is missing.
        return None

    return None
