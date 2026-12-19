"""Offline tests for vision_order.py. Run python3 -m unittest discover -s tools -p test_vision_order.py."""
import base64
import contextlib
import io
import json
from pathlib import Path
import sys
import unittest
import zlib
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vision_order as order  # noqa: E402


class OrderTests(unittest.TestCase):
    def test_images_and_schema_in_actual_request(self):
        server = order.OrderServer("http://127.0.0.1")
        cases = list(order.cases())
        self.assertEqual(len({tuple(labels) for _, labels in cases}), 22)
        for family, labels in cases:
            size = 1 if family == "single" else 8
            self.assertEqual(len(labels), size)
            body = server.body(order.messages(labels), 160, stream=True)
            content = body["messages"][0]["content"]
            schema = body["response_format"]["json_schema"]["schema"]
            self.assertEqual(schema["required"], order.keys(size))
            self.assertEqual(len(content), 2 * size + 1)
            self.assertFalse(body["chat_template_kwargs"]["thinking"])
            for i, name in enumerate(labels):
                self.assertEqual(content[2 * i]["text"], "p%d\n" % (i + 1))
                url = content[2 * i + 1]["image_url"]["url"]
                pixels = zlib.decompress(base64.b64decode(url.split(",")[1])[41:-16])
                self.assertEqual(pixels, order.card_pixels(order.COLORS[name]))

    def test_mapping_and_repeated_first(self):
        def grade(text, reason="stop"):
            return order.result({"text": text, "finish_reason": reason}, ["blue", "red"])

        good = '{"p2":"red","p1":"blue"}'
        self.assertEqual(grade(good)["status"], "pass")
        self.assertEqual(grade(good, "length")["status"], "incomplete")
        self.assertEqual(grade('{"p1":"red","p2":"blue"}')["status"], "wrong")
        self.assertTrue(grade('{"p1":"blue","p2":"blue"}')["repeated_first"])
        self.assertFalse(grade('{"p1":"red","p2":"red"}')["repeated_first"])
        for bad in ('{}', '["blue","red"]', 'not JSON', '{"p1":"blue","p2":null}',
                    '{"p1":"blue","p1":"blue","p2":"red"}', '{"p1":"blue","p2":"red","p3":"red"}'):
            self.assertEqual(grade(bad)["status"], "invalid")

    def test_exit_status(self):
        def replies():
            return [{"text": json.dumps(dict(zip(order.keys(len(labels)), labels))), "finish_reason": "stop"}
                    for _, labels in order.cases()]

        with contextlib.redirect_stdout(io.StringIO()) as out:
            server = Mock()
            server.stream.side_effect = replies()
            self.assertEqual(order.run(server), 0)
            self.assertEqual(server.stream.call_count, 22)
            wrong = replies()
            wrong[0]["text"] = '{"p1":"white"}'
            server.stream.side_effect = wrong
            self.assertEqual(order.run(server), 1)
            server.stream.side_effect = [{"error": "private server response", "http_status": 503}]
            self.assertEqual(order.run(server), 2)
            self.assertNotIn("private server response", out.getvalue())
