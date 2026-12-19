#!/usr/bin/env python3
"""Check both system marks (#240) on an idle server with SESSION_MARKS=1.

Run python3 tools/session_marks_check.py [--vision] with API_URL as in client.py.
Each case uses fresh text. Keep the second system and the user longer than the
512-row mark gap so both snapshots fit. No timing threshold or fixed token IDs.
"""
import argparse
import json
import os
import secrets
import sys
import urllib.request

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from client import MODEL, URL, open_url  # noqa: E402
from spill_check import picture  # noqa: E402


def check(count):
    first = secrets.token_hex(16) + "\n" + "Shared project background and instructions.\n" * 1150
    tools = [{"type": "function", "function": {"name": f"example_{i}", "description": "Unused.",
              "parameters": {"type": "object", "properties": {}}}} for i in range(12)]
    images = [{"type": "image_url", "image_url": {"url": picture(f"P{i}")}} for i in range(count)]
    hits = []
    for project, task in [("Red", "Alpha"), ("Red", "Beta"), ("Green", "Alpha")]:
        second = project + "\n" + "Details for this particular project.\n" * 200
        user = task + "\n" + "Notes for this task.\n" * 180 + "Reply OK without tools."
        content = [{"type": "text", "text": user}, *images] if images else user
        messages = [{"role": "system", "content": first}, {"role": "system", "content": second},
                    {"role": "user", "content": content}]
        body = {"model": MODEL, "messages": messages, "tools": tools, "temperature": 0,
                "max_tokens": 8, "chat_template_kwargs": {"enable_thinking": False}}
        req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
        with open_url(req, timeout=180) as response:
            usage = json.load(response)["usage"]
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        if cached is None:
            sys.exit("Missing usage.prompt_tokens_details.cached_tokens")
        hits.append(cached)
        print(f"images={count} {project}/{task}: cached={cached}/{usage['prompt_tokens']}")
    cold, same_system, changed_system = hits
    # A tiny common header is not evidence that the large first system was reused.
    return cold < 512 and 4096 <= changed_system < same_system


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vision", action="store_true", help="also check one and two images")
    args = parser.parse_args()
    failed = [n for n in range(3 if args.vision else 1) if not check(n)]
    if failed:
        sys.exit(f"Missing distinct system marks for image counts {failed}")
