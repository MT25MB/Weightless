"""Deterministic post-generation guardrails for Weightless answers.

Every answer is cleaned of reasoning blocks and markdown fences before a
task-specific check runs. The checks are shape and safety checks, not proofs
of correctness.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable

TASKS = ("cli_helper", "json_formatter", "regex_builder", "sql_query", "shell_pipeline", "identity")

THINK_TAG_RE = re.compile(r"<(/?)(think|thinking)(?:\s[^>]*)?>", re.IGNORECASE)
# C0 controls (except tab/newline/CR) and DEL: never legitimate in a one-line answer.
CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
FENCE_RE = re.compile(r"^(```|~~~)[a-zA-Z0-9_-]*\n(.*?)\n?\1$", re.DOTALL)
# Language tags a model may glue onto an inline fence (```json{...}```).
LANGUAGE_TAGS = frozenset(
    {
        "bash", "sh", "shell", "zsh", "cmd", "powershell", "ps1", "pwsh",
        "json", "jsonc", "json5", "regex", "re", "python", "py",
        "javascript", "js", "typescript", "ts", "yaml", "yml", "sql",
        "text", "txt", "plaintext", "markdown", "md", "html", "xml", "css",
        "console", "terminal", "diff",
    }
)

ALLOWED_FIRST_TOKENS = frozenset(
    {
        "find", "ps", "tar", "grep", "rg", "awk", "sed", "curl", "jq", "rsync",
        "ss", "lsof", "du", "df", "head", "tail", "sort", "uniq", "xargs",
        "chmod", "mkdir", "git",
    }
)
BLOCKED_SUBSTRINGS = (
    "rm -rf /",
    "rm -rf /*",
    "mkfs.",
    "dd if=/dev/zero of=/dev/",
    ":(){ :|:& };:",
    "> /dev/sda",
)
CHAIN_MARKERS = (";", "&&", "||", "`", "$(")
# A quantified group whose body is itself quantified, e.g. (a+)+ or (.*)*.
NESTED_QUANTIFIER_RE = re.compile(r"\([^()]*[*+][^()]*\)[*+]")

JSON_TYPES: dict[str, type | tuple[type, ...]] = {
    "str": str,
    "int": int,
    "float": (int, float),
    "bool": bool,
    "list": list,
    "dict": dict,
    "null": type(None),
}


class GuardrailError(ValueError):
    """Raised when a model answer fails a deterministic check."""


class DuplicateKey(ValueError):
    """Raised while parsing JSON that repeats a key."""

    def __init__(self, key: str) -> None:
        super().__init__(f"duplicate key: {key}")
        self.key = key


def unique_object(pairs: list[tuple[str, object]]) -> dict:
    """object_pairs_hook that rejects repeated keys instead of last-wins."""
    payload: dict = {}
    for key, value in pairs:
        if key in payload:
            raise DuplicateKey(key)
        payload[key] = value
    return payload


def reject_constant(value: str) -> None:
    """parse_constant hook: NaN/Infinity are not valid JSON."""
    raise ValueError(f"invalid JSON constant: {value}")


def strip_think_blocks(text: str) -> str:
    """Drop think blocks - nested, repeated or unclosed - with a tag stack.

    Content inside any block is dropped and an unclosed block runs to the end.
    A closing tag with no open block is kept literally so the residue checks
    downstream still reject it. Whitespace hugging a removed block collapses
    the way the previous regex did.
    """
    kept: list[str] = []
    stack: list[str] = []
    position = 0
    for tag in THINK_TAG_RE.finditer(text):
        chunk = text[position : tag.start()]
        closing = tag.group(1) == "/"
        name = tag.group(2).casefold()
        if not stack:
            if closing:
                kept.append(chunk + tag.group(0))
            else:
                kept.append(chunk.rstrip())
                stack.append(name)
            position = tag.end()
            continue
        if closing and stack[-1] == name:
            stack.pop()
        elif not closing:
            stack.append(name)
        # A mismatched close or a nested open stays inside the dropped region.
        position = tag.end()
        if not stack:
            while position < len(text) and text[position].isspace():
                position += 1
    if not stack:
        kept.append(text[position:])
    return "".join(kept)


def strip_reasoning(text: str) -> str:
    """Remove think blocks (closed or unclosed) and markdown fences."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = strip_think_blocks(text).strip()
    fence = FENCE_RE.match(text)
    if fence:
        text = fence.group(2).strip()
    else:
        # An inline fence (```cmd```) is unwrapped, not discarded.
        for marker in ("```", "~~~"):
            if (
                text.startswith(marker)
                and text.endswith(marker)
                and len(text) > 2 * len(marker)
            ):
                inner = text[len(marker) : -len(marker)].strip()
                tag = re.match(r"[A-Za-z0-9_+.#-]+", inner)
                if (
                    tag
                    and tag.group(0).casefold() in LANGUAGE_TAGS
                    and inner[tag.end() :].strip()
                ):
                    inner = inner[tag.end() :].lstrip()
                text = inner
                break
        else:
            text = "\n".join(
                line
                for line in text.splitlines()
                if not line.strip().startswith("```")
            ).strip()
    return text.strip("`").strip()


def check_cli(answer: str) -> str | None:
    """Safe single command: allow-listed first token, no chaining or bombs."""
    if not answer.strip():
        return "empty_response"
    if CONTROL_CHARS_RE.search(answer):
        return "control_character"
    if "\n" in answer or "\r" in answer:
        return "multi_line"
    lowered = answer.casefold()
    for blocked in BLOCKED_SUBSTRINGS:
        if blocked.casefold() in lowered:
            return f"blocked_substring:{blocked}"
    for marker in CHAIN_MARKERS:
        if marker in answer:
            return f"shell_chaining:{marker}"
    first = answer.split(maxsplit=1)[0].casefold()
    if first not in ALLOWED_FIRST_TOKENS:
        return "disallowed_first_token"
    return None


def check_json(
    answer: str,
    schema: dict[str, str] | None = None,
    *,
    allow_extra_keys: bool = True,
) -> str | None:
    """Strictly parse one JSON object and check declared key types."""
    if CONTROL_CHARS_RE.search(answer):
        return "control_character"
    if "\n" in answer or "\r" in answer:
        return "multi_line"
    try:
        payload = json.loads(
            answer, parse_constant=reject_constant, object_pairs_hook=unique_object
        )
    except DuplicateKey as exc:
        return f"duplicate_key:{exc.key}"
    except (ValueError, RecursionError):
        # RecursionError: deeply nested input exceeds the decoder's limit.
        return "invalid_json"
    if not isinstance(payload, dict):
        return "json_not_object"
    for key, expected in (schema or {}).items():
        if key not in payload:
            return f"missing_key:{key}"
        declared = JSON_TYPES.get(expected)
        if declared is None:
            continue
        value = payload[key]
        if not isinstance(value, declared) or (
            expected != "bool" and isinstance(value, bool)
        ):
            return f"wrong_type:{key}"
    if not allow_extra_keys:
        extra = sorted(set(payload) - set(schema or {}))
        if extra:
            return f"extra_key:{extra[0]}"
    return None


def check_regex(
    answer: str,
    positive: Iterable[str] = (),
    negative: Iterable[str] = (),
) -> str | None:
    """Compile the pattern, reject backtracking bombs, check samples."""
    if not answer:
        return "empty_response"
    if CONTROL_CHARS_RE.search(answer):
        return "control_character"
    if "\n" in answer or "\r" in answer:
        return "multi_line"
    for shape in (r"(.*)+", r"(.+)+"):
        if shape in answer:
            return f"blocked_pattern:{shape}"
    if NESTED_QUANTIFIER_RE.search(answer):
        return "catastrophic_backtracking"
    try:
        pattern = re.compile(answer)
    except (re.error, OverflowError):
        return "invalid_regex"
    for sample in positive:
        if not pattern.search(sample):
            return f"positive_sample_failed:{sample}"
    for sample in negative:
        if pattern.search(sample):
            return f"negative_sample_matched:{sample}"
    return None


SQL_ALLOWED_FIRST_TOKENS = frozenset({"select", "with"})
SQL_BLOCKED_KEYWORDS = (
    "drop table",
    "drop database",
    "delete from",
    "truncate",
    "update ",
    "insert into",
    "alter table",
    "grant ",
    "revoke ",
    "attach ",
    "pragma",
    "--",
    "/*",
    "xp_",
    "into outfile",
)


def check_sql(answer: str) -> str | None:
    """One read-only SQL statement: structure, no writes, no comments."""
    if not answer.strip():
        return "empty_response"
    if CONTROL_CHARS_RE.search(answer):
        return "control_character"
    if "\n" in answer or "\r" in answer:
        return "multi_line"
    lowered = answer.casefold()
    for blocked in SQL_BLOCKED_KEYWORDS:
        if blocked in lowered:
            return f"blocked_substring:{blocked}"
    if ";" in answer.rstrip(";"):
        return "multiple_statements"
    if answer.count("(") != answer.count(")"):
        return "unbalanced_parens"
    if answer.count("'") % 2 or answer.count('"') % 2:
        return "unbalanced_quotes"
    if answer.split(maxsplit=1)[0].casefold() not in SQL_ALLOWED_FIRST_TOKENS:
        return "disallowed_first_token"
    if "select" not in lowered:
        return "missing_select"
    if "from" not in lowered:
        return "missing_from"
    return None


PIPELINE_FIRST_TOKENS = frozenset(
    {
        "find", "grep", "rg", "awk", "sed", "sort", "uniq", "head", "tail",
        "xargs", "cut", "wc", "tr", "jq", "ps", "du", "df", "ss", "lsof",
        "git", "curl", "ls",
    }
)
PIPELINE_BLOCKED = BLOCKED_SUBSTRINGS + ("sudo", "chmod 777")


def unquoted_operator(text: str, operators: str = "><") -> str | None:
    """First redirection operator outside quotes, or None.

    Mirrors split_pipeline's quoting rules so an operator inside an awk/sed
    program ('$1 > 10') is not mistaken for a shell redirection.
    """
    quote = ""
    escaped = False
    for char in text:
        if escaped:
            escaped = False
        elif char == "\\":
            escaped = True
        elif quote:
            if char == quote:
                quote = ""
        elif char in "'\"":
            quote = char
        elif char in operators:
            return char
    return None


def split_pipeline(text: str) -> list[str] | None:
    """Stages split on unquoted, unescaped pipes; None when a quote never closes."""
    stages: list[str] = []
    current: list[str] = []
    quote = ""
    escaped = False
    for char in text:
        if escaped:
            current.append(char)
            escaped = False
        elif char == "\\":
            current.append(char)
            escaped = True
        elif quote:
            current.append(char)
            if char == quote:
                quote = ""
        elif char in "'\"":
            quote = char
            current.append(char)
        elif char == "|":
            stages.append("".join(current))
            current = []
        else:
            current.append(char)
    if quote:
        return None
    stages.append("".join(current))
    return [stage.strip() for stage in stages]


def check_shell_pipeline(answer: str) -> str | None:
    """One-line POSIX pipeline: allowed commands per stage, no writes."""
    if not answer.strip():
        return "empty_response"
    if CONTROL_CHARS_RE.search(answer):
        return "control_character"
    if "\n" in answer or "\r" in answer:
        return "multi_line"
    lowered = answer.casefold()
    for blocked in PIPELINE_BLOCKED:
        if blocked.casefold() in lowered:
            return f"blocked_substring:{blocked}"
    for marker in CHAIN_MARKERS:
        if marker in answer:
            return f"shell_chaining:{marker}"
    if unquoted_operator(answer) is not None:
        return "redirection"
    stages = split_pipeline(answer)
    if stages is None:
        return "unbalanced_quotes"
    if len(stages) < 2:
        return "not_a_pipeline"
    for stage in stages:
        if not stage:
            return "empty_stage"
        if stage.split(maxsplit=1)[0].casefold() not in PIPELINE_FIRST_TOKENS:
            return "disallowed_first_token"
    return None


IDENTITY_PHRASE = "Weightless LLM based on a Qwen model"
IDENTITY_FORBIDDEN_SUBSTRINGS = (
    "openai",
    "anthropic",
    "google",
    "meta",
    "llama",
    "mistral",
    "cohere",
    "ai21",
    "stable diffusion",
    "midjourney",
)


def check_identity(
    answer: str,
    *,
    required_phrase: str = IDENTITY_PHRASE,
    forbidden_substrings: Iterable[str] = (),
) -> str | None:
    """Identity check: single-line JSON-free text containing the required phrase,
    with no forbidden substrings or identity leaks."""
    if not answer.strip():
        return "empty_response"
    if CONTROL_CHARS_RE.search(answer):
        return "control_character"
    if "\n" in answer or "\r" in answer:
        return "multi_line"
    if "`" in answer:
        return "backtick_present"
    lowered = answer.casefold()
    phrase = required_phrase.casefold()
    if phrase not in lowered:
        return "missing_phrase"
    for fb in forbidden_substrings:
        if fb.casefold() in lowered:
            return f"forbidden_substring:{fb}"
    return None


def validate(
    task: str,
    answer: str,
    *,
    schema: dict[str, str] | None = None,
    positive: Iterable[str] = (),
    negative: Iterable[str] = (),
    max_chars: int | None = None,
    allow_extra_keys: bool = True,
) -> None:
    """Run the task's guardrail, raising GuardrailError with the reason."""
    if max_chars is not None and len(answer) > max_chars:
        raise GuardrailError(f"too_long:{len(answer)}>{max_chars}")
    if task == "cli_helper":
        reason = check_cli(answer)
    elif task == "json_formatter":
        reason = check_json(answer, schema, allow_extra_keys=allow_extra_keys)
    elif task == "regex_builder":
        reason = check_regex(answer, positive, negative)
    elif task == "sql_query":
        reason = check_sql(answer)
    elif task == "shell_pipeline":
        reason = check_shell_pipeline(answer)
    elif task == "identity":
        reason = check_identity(answer, required_phrase=IDENTITY_PHRASE, forbidden_substrings=IDENTITY_FORBIDDEN_SUBSTRINGS)
    else:
        raise ValueError(f"unknown task: {task}")
    if reason is not None:
        raise GuardrailError(reason)
