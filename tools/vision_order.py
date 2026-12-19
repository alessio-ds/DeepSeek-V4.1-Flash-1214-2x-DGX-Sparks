"""Check whether an already running vision server can bind eight color cards to the right slots.

Run python3 tools/vision_order.py on the head. Each line is a JSON result.
Six single-card controls precede two families of eight rotations. The cards
are generated in memory. A pass requires a finished, exact mapping for every request.
"""
import argparse
import base64
import json
import struct
import zlib

import checklib


def card_pixels(rgb):
    """Unmarked 384 x 256 RGB scanlines: centered 224 x 160 solid swatch on a neutral gray frame.

    A flat 100%-uniform image has zero spatial gradient and collapses inside ViT LayerNorm across
    repeated cards (even at full FP8); adding a fixed neutral frame keeps every card unmarked while
    giving the vision tower real spatial contrast.
    """
    gray = bytes.fromhex("808080")
    border = bytes.fromhex("282828")
    fill = bytes.fromhex(rgb)
    row_gray = b"\0" + gray * 384
    row_edge = b"\0" + gray * 76 + border * 232 + gray * 76
    row_fill = b"\0" + gray * 76 + border * 4 + fill * 224 + border * 4 + gray * 76
    return row_gray * 44 + row_edge * 4 + row_fill * 160 + row_edge * 4 + row_gray * 44


def card(rgb):
    """Opaque, unmarked 384 x 256 RGB PNG with no filename or ancillary chunks."""
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    header = struct.pack(">IIBBBBB", 384, 256, 8, 2, 0, 0, 0)
    pixels = card_pixels(rgb)
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(pixels))
           + chunk(b"IEND", b""))
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}}


COLORS = {"black": "000000", "blue": "0000ff", "green": "00ff00", "red": "ff0000",
          "white": "ffffff", "yellow": "ffff00"}
CARDS = {name: card(rgb) for name, rgb in COLORS.items()}


def cases():
    for color in COLORS:
        yield "single", [color]
    for family, order in (
        ("mixed", "black red blue yellow blue white yellow green"),
        ("similar", "yellow yellow black yellow yellow green yellow yellow"),
    ):
        names = order.split()
        for i in range(len(names)):
            yield family, names[i:] + names[:i]


def keys(size):
    return ["p" + str(i + 1) for i in range(size)]


def messages(order):
    content = []
    for key, color in zip(keys(len(order)), order):
        content.extend([{"type": "text", "text": key + "\n"}, CARDS[color]])
    content.append({"type": "text", "text": (
        "Give exactly one lowercase color for the centered colored rectangle in each attached picture. "
        "Use the printed p-number as the key, even when labels repeat. Choose from " + ", ".join(COLORS) + ". "
        "Name the entire picture once regardless of the number of pieces. Return only the requested JSON object.")})
    return [{"role": "user", "content": content}]


class OrderServer(checklib.Server):
    def body(self, messages, max_tokens, stream=False):
        body = super().body(messages, max_tokens, stream)
        required = keys(sum(part["type"] == "image_url" for part in messages[0]["content"]))
        schema = {"type": "object", "properties": {k: {"type": "string"} for k in required},
                  "required": required, "additionalProperties": False}
        body["response_format"] = {"type": "json_schema", "json_schema": {
            "name": "picture_labels", "strict": True, "schema": schema}}
        body["chat_template_kwargs"] = {"thinking": False}
        body.pop("seed", None)
        return body


def unique_object(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("duplicate key")
    return dict(pairs)


def result(row, expected):
    if row.get("error"):
        return {"status": "server_error", "http_status": row.get("http_status")}
    if row.get("finish_reason") != "stop":
        return {"status": "incomplete"}
    try:
        data = json.loads(row.get("text", ""), object_pairs_hook=unique_object)
    except (ValueError, TypeError):
        return {"status": "invalid"}
    required = keys(len(expected))
    if not isinstance(data, dict) or set(data) != set(required):
        return {"status": "invalid"}
    got = [data[k] for k in required]
    if any(not isinstance(v, str) or v not in COLORS for v in got):
        return {"status": "invalid"}
    return {"status": "pass" if got == expected else "wrong", "got": got,
            "repeated_first": len(set(expected)) > 1 and set(got) == {expected[0]}}


def run(server):
    passed, total, repeated = {}, {}, 0
    for family, order in cases():
        row = server.stream(messages(order), 32 if len(order) == 1 else 160, keep_text=True)
        answer = result(row, order)
        print(json.dumps(dict(family=family, expected=order, **answer)), flush=True)
        if answer["status"] == "server_error":
            return 2
        total[family] = total.get(family, 0) + 1
        passed[family] = passed.get(family, 0) + int(answer["status"] == "pass")
        repeated += int(answer.get("repeated_first", False))
    print(json.dumps(dict(passed=passed, total=total, repeated_first=repeated)))
    return int(passed != total)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=checklib.default_url())
    parser.add_argument("--model", default=checklib.DEFAULT_MODEL)
    checklib.add_api_key_arg(parser)
    args = checklib.use_api_key_args(parser.parse_args())
    raise SystemExit(run(OrderServer(args.url, args.model, timeout=120)))
