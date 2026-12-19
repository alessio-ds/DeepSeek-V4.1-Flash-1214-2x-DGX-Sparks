#!/usr/bin/env python3
"""Check concurrent sampled replies for leaked sentence markers (#173, #210).

Use a private server. The default sends four identical prose requests. Repeat
with --distinct, --stream, --tool or --thinking. No tool is executed. Only
counts and fixed status labels are printed. A clean run cannot rule out an
intermittent failure. The client barrier synchronizes sends, not GPU work.
A token limit, an empty reply and a bad tool call each have a status distinct
from leaked markers. Any failed request gives a nonzero exit code.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
import json
from pathlib import Path
import sys
import threading
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python3 -I
import checklib as C  # noqa: E402

MARKERS = ("<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>",
           "<|begin_of_sentence|>", "<|end_of_sentence|>")
PREFIXES = {s[:i] for s in MARKERS for i in range(1, len(s))}
TOOL = {"type": "function", "function": {"name": "save_label", "description": "Record one label.",
        "parameters": {"type": "object", "properties": {"label": {"type": "string"}},
                       "required": ["label"], "additionalProperties": False}}}


def payload(args, index):
    text = ("Call save_label exactly once with the label bicycle." if args.tool else
            "Write a 600-word essay about the history of bicycles.")
    if args.distinct:
        text += f" This is request number {index + 1}."
    body = dict(model=args.model, stream=args.stream, max_tokens=args.tokens, temperature=args.temperature,
                messages=[dict(role="user", content=text)], chat_template_kwargs={"thinking": args.thinking})
    if args.thinking:
        body["reasoning_effort"] = "max"
    if args.tool:
        body["tools"] = [TOOL]
    return body


def _strict_object_pairs(pairs):
    obj = {}
    for k, v in pairs:
        if k in obj:
            raise ValueError(f"duplicate JSON key: {k}")
        obj[k] = v
    return obj


def _reject_constant(val):
    raise ValueError(f"nonstandard JSON constant: {val}")


def strict_json_loads(text):
    return json.loads(text, object_pairs_hook=_strict_object_pairs, parse_constant=_reject_constant)


def events(response, stream):
    if not stream:
        yield strict_json_loads(response.read().decode("utf-8"))
        return
    for line in response:
        if line.startswith(b"data:"):
            data = line[5:].strip()
            if data == b"[DONE]":
                return
            yield strict_json_loads(data.decode("utf-8"))
    raise ValueError("truncated stream")


def inspect(chunks, stream, tool, counts=None):
    if counts is None:
        counts = Counter()
    tails, calls = {}, {}
    finish = None
    visible = refused = False

    def scan(field, value, index=None):
        if value is None:
            return
        if not isinstance(value, str):
            raise ValueError("uninspectable field")
        key = (field, index)
        joined = tails.get(key, "") + value
        # Retain only an unfinished prefix. Never join channels or tool indices.
        for marker in MARKERS:
            hits = joined.count(marker)
            if hits:
                counts[field] += hits
        suffix = joined[joined.rfind("<"):]
        tails[key] = suffix if suffix in PREFIXES else ""

    for event in chunks:
        if "error" in event:
            raise ValueError("server error")
        choices = event.get("choices", [])
        if not choices and event.get("usage"):
            continue
        choice, = choices
        if choice.get("index", 0) != 0 or finish is not None:
            raise ValueError("unexpected choice")
        msg = choice["delta" if stream else "message"]
        if msg.get("role") not in (None, "assistant"):
            raise ValueError("unexpected role")
        if msg.get("reasoning_details"):
            raise ValueError("uninspectable reasoning")
        for field in ("content", "refusal", "reasoning", "reasoning_content"):
            scan(field, msg.get(field))
        refused |= bool(msg.get("refusal"))
        visible |= bool((msg.get("content") or "").strip())
        for i, call in enumerate(msg.get("tool_calls") or []):
            ctype = call.get("type")
            if ctype not in (None, "function"):
                raise ValueError("unexpected tool type")
            cid = call.get("id")
            if cid is not None and not isinstance(cid, str):
                raise ValueError("invalid tool id")
            index = call["index"] if stream else i
            if type(index) is not int or index < 0:
                raise ValueError("invalid tool index")
            parts = calls.setdefault(index, {"name": "", "arguments": "", "id": None, "type": None})
            if cid:
                if parts["id"] is not None and parts["id"] != cid:
                    raise ValueError("conflicting tool id")
                parts["id"] = cid
            if ctype is not None:
                if parts["type"] is not None and parts["type"] != ctype:
                    raise ValueError("conflicting tool type")
                parts["type"] = ctype
            fn = call.get("function") or {}
            for field in ("name", "arguments"):
                value = fn.get(field)
                scan(field, value, index)
                parts[field] += value or ""
        finish = choice.get("finish_reason")
    if finish not in ("stop", "length", "tool_calls"):
        raise ValueError("missing or unknown finish")
    if counts:
        status = "markers"
    elif refused:
        status = "refusal"
    elif finish == "length":
        status = "cutoff"
    elif tool:
        valid = (
            finish == "tool_calls"
            and set(calls) == {0}
            and calls[0]["name"] == "save_label"
            and bool(calls[0]["id"])
            and calls[0]["type"] == "function"
        )
        if valid:
            try:
                valid = strict_json_loads(calls[0]["arguments"]) == {"label": "bicycle"}
            except ValueError:
                valid = False
        status = "ok" if valid else "invalid_tool"
    else:
        status = "ok" if visible and not calls and finish != "tool_calls" else "invalid_prose"
    return dict(status=status, finish=finish, markers=dict(counts))


def send(req, gate, args):
    counts = Counter()
    try:
        gate.wait(timeout=30)
        with C.OPENER.open(req, timeout=600) as response:
            return inspect(events(response, args.stream), args.stream, args.tool, counts)
    except (OSError, HTTPException, ValueError, TypeError, KeyError, AttributeError, threading.BrokenBarrierError):
        # Never echo response bodies (including error responses) or credentials.
        return {"status": "request_or_protocol_error", "markers": dict(counts)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=C.default_url())
    parser.add_argument("--model", default=C.DEFAULT_MODEL)
    parser.add_argument("--streams", type=int, default=4)
    parser.add_argument("--reps", type=int, default=1)
    parser.add_argument("--tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--distinct", action="store_true", help="vary prompts within each batch")
    parser.add_argument("--stream", action="store_true", help="inspect SSE deltas instead of JSON")
    parser.add_argument("--thinking", action="store_true", help="enable thinking with max effort")
    parser.add_argument("--tool", action="store_true", help="require a typed save_label call instead of prose")
    a = C.use_api_key_args(C.add_api_key_arg(parser).parse_args(argv))
    if min(a.reps, a.streams, a.tokens) < 1 or not 0 <= a.temperature <= 2:
        parser.error("positive counts and a temperature in [0, 2] required")
    endpoint = C.Server(a.url, a.model).url + "/v1/chat/completions"
    totals = Counter()
    with ThreadPoolExecutor(max_workers=a.streams) as pool:
        for rep in range(a.reps):
            gate = threading.Barrier(a.streams)
            requests = [urllib.request.Request(endpoint, json.dumps(payload(a, i)).encode(), C.headers())
                        for i in range(a.streams)]
            jobs = [pool.submit(send, req, gate, a) for req in requests]
            for i, job in enumerate(jobs):
                row = job.result()
                totals[row["status"]] += 1
                print(json.dumps(dict(repetition=rep + 1, request=i + 1, **row)), flush=True)
            if totals["request_or_protocol_error"]:
                break
    print(json.dumps(dict(totals=totals)))
    return int(set(totals) != {"ok"})


if __name__ == "__main__":
    sys.exit(main())
