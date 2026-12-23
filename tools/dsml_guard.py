"""Opt-in reply guard for single-choice Chat Completions with tools.

Use before displaying a reply or dispatching calls. For streams this buffers
one turn, including its terminal chunk, so a rejected attempt never escapes.
See test_dsml_guard.py for examples using decoded OpenAI response objects.
"""
import re
from dataclasses import dataclass

_MARKER = re.compile(r"<\s*/?\s*[｜|]\s*DSML\s*[｜|]", re.IGNORECASE)
_RETRY = (
    "Do not print tool markup. Respect tool_choice and use only the supplied "
    "tool schemas. If no suitable tool is available, explain the limitation "
    "in plain language. Do not repeat completed actions."
)


@dataclass
class Reply:
    # A single response or a list of decoded chunks, following request.stream.
    data: object
    suppressed: bool
    retried: bool


def _retry_request(body):
    messages = list(body["messages"])
    if messages and messages[0]["role"] == "system":
        system = messages[0]
        content = system["content"]
        if isinstance(content, str):
            content += "\n\n" + _RETRY
        else:
            content = [*content, {"type": "text", "text": _RETRY}]
        messages[0] = dict(system, content=content)
    else:
        messages.insert(0, {"role": "system", "content": _RETRY})
    return dict(body, messages=messages)


def guarded_chat(body, send, *, retry=False):
    """Call send(body) once, optionally regenerating a markup-only reply once.

    send returns a fresh JSON dict or an iterable of decoded SSE data dicts
    (excluding [DONE]). It must raise on HTTP errors or a truncated stream.
    The guard edits the returned objects in place. It never interprets DSML
    as a call. Check suppressed before relying on the reply as a final answer.
    """
    if not body.get("tools") or body.get("n", 1) != 1:
        raise ValueError("Expected tools and exactly one choice")
    stream = body.get("stream", False)
    field = "delta" if stream else "message"
    for attempt in range(2):
        result = send(_retry_request(body) if attempt else body)
        data = list(result) if stream else result
        parts = []
        finished = False
        for frame in data if stream else [data]:
            if "error" in frame:
                raise ValueError("Chat Completions error response")
            for choice in frame["choices"]:  # usage-only chunks have no choices
                if choice.get("index", 0) != 0:
                    raise ValueError("Unexpected choice index")
                parts.append(choice[field])
                finished |= choice.get("finish_reason") is not None
        if not finished:
            raise ValueError("Incomplete Chat Completions reply")

        # Match across chunk boundaries, only in visible content. Tool
        # arguments can legitimately contain literal DSML examples.
        text = "".join(part.get("content") or "" for part in parts)
        marker = _MARKER.search(text)
        if marker is None:
            return Reply(data, False, bool(attempt))

        native = any(p.get("tool_calls") or p.get("function_call") for p in parts)
        prefix = text[:marker.start()]
        if retry and not attempt and not native and not prefix.strip():
            continue

        # Preserve native calls, usage and finish reasons. Suppress the entire
        # suffix, including incomplete envelopes cut off at the token budget.
        remaining = len(prefix)
        for part in parts:
            content = part.get("content")
            if content:
                part["content"] = content[:remaining]
                remaining = max(0, remaining - len(content))
        return Reply(data, True, bool(attempt))
