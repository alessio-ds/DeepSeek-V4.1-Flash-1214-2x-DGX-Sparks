"""CPU-only checks. The HTTP client is substituted before it sends anything."""
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import threading
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import concurrent_check as check  # noqa: E402


def event(delta, finish=None):
    return {"choices": [{"delta": delta, "finish_reason": finish}]}


def sse(*chunks):
    return b"".join(b"data: " + json.dumps(x, ensure_ascii=False).encode() + b"\n\n" for x in chunks)


class ConcurrentTests(unittest.TestCase):
    def test_all_splits_and_finishes(self):
        for field in ("content", "reasoning", "reasoning_content", "refusal"):
            for marker in check.MARKERS:
                for i in range(len(marker) + 1):
                    chunks = [event({field: "text" + marker[:i]}), event({field: marker[i:] + marker}),
                              event({field: ""}, "stop"), {"choices": [], "usage": {"completion_tokens": 5}}]
                    row = check.inspect(chunks, True, False)
                    self.assertEqual(row, {"status": "markers", "markers": {field: 2}, "finish": "stop"})

    def test_separate_fields_and_tool_indices(self):
        def call(index, **fn):
            return {"index": index, "function": fn}
        bos = check.MARKERS[0]
        events = [event({"content": bos[:6], "reasoning": bos[6:], "tool_calls": [
            call(0, arguments=bos[:6]), call(1, arguments=bos[6:])]}, "length")]
        self.assertEqual(check.inspect(events, True, True)["status"], "cutoff")
        parts = [event({"tool_calls": [call(0, arguments=ch)]}) for ch in bos * 5]
        row = check.inspect(parts + [event({}, "length")], True, True)
        self.assertEqual(row["markers"], {"arguments": 5})
        complete = [event({"tool_calls": [{"index": 0, "id": "call_0", "type": "function", "function": {"name": "save_", "arguments": '{"label":'}}]}),
                    event({"tool_calls": [call(0, name="label", arguments='"bicycle"}')]}, "tool_calls")]
        self.assertEqual(check.inspect(complete, True, True)["status"], "ok")
        complete[1]["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"] = "true}"
        self.assertEqual(check.inspect(complete, True, True)["status"], "invalid_tool")

    def test_nonstream_and_missing_output(self):
        def check_reply(msg):
            data = {"choices": [{"message": msg, "finish_reason": "stop"}]}
            return check.inspect([data], False, False)["status"]
        self.assertEqual(check_reply({"content": "bike"}), "ok")
        self.assertEqual(check_reply({"content": " ", "reasoning": "bike"}), "invalid_prose")
        self.assertEqual(check_reply({"refusal": "declined"}), "refusal")
        with self.assertRaises(ValueError):
            check_reply({"role": "user", "content": "bike"})
        with self.assertRaises(ValueError):
            check_reply({"tool_calls": [{"type": "other"}]})
        self.assertEqual(check_reply({"tool_calls": [{"function": {"name": check.MARKERS[0]}}]}), "markers")

    def run_cli(self, args, response, count=4):
        # A second barrier at the simulated transport fails if the client sends serially.
        gate = threading.Barrier(count)
        sent, output = [], io.StringIO()

        def reply(req, timeout):
            self.assertEqual(req.get_header("Authorization"), "Bearer private-key")
            sent.append(json.loads(req.data))
            gate.wait(timeout=3)
            return io.BytesIO(response)

        with patch.object(check.C.OPENER, "open", side_effect=reply), contextlib.redirect_stdout(output), \
                patch.dict(os.environ, {"API_KEY": "private-key"}):
            rc = check.main(args)
        self.assertNotIn("private", output.getvalue())
        return rc, sent, [json.loads(line) for line in output.getvalue().splitlines()]

    def test_barrier_and_no_private_output(self):
        response = sse(event({"content": "private", "reasoning_content": check.MARKERS[0]}, "stop"))
        rc, sent, result = self.run_cli(["--stream", "--thinking"], response + b"data: [DONE]\n")
        self.assertEqual((rc, result[-1]["totals"]), (1, {"markers": 4}))
        self.assertEqual(len(sent), 4)
        self.assertTrue(all(r == sent[0] for r in sent))
        self.assertEqual(sent[0]["reasoning_effort"], "max")
        self.assertNotIn("seed", sent[0])
        rc, sent, result = self.run_cli(["--stream", "--reps", "2"], response)
        self.assertEqual((rc, len(sent), result[-1]["totals"]), (1, 4, {"request_or_protocol_error": 4}))
        self.assertTrue(all(row["markers"] == {"reasoning_content": 1} for row in result[:-1]))

    def test_protocol_and_credentials(self):
        for data in (b'{"error":{"message":"private"}}', b'{"choices":[]}', b'private',
                     b'{"choices":[{"message":{"content":"private"}}]}'):
            rc, _, result = self.run_cli(["--streams", "1"], data, 1)
            self.assertEqual((rc, result[-1]["totals"]), (1, {"request_or_protocol_error": 1}))
        with patch.object(check.C.OPENER, "open") as client, contextlib.redirect_stderr(io.StringIO()):
            for args in (["--streams", "0"], ["--temperature", "nan"], ["--reps", "-3"]):
                with self.assertRaises(SystemExit):
                    check.main(args)
            client.assert_not_called()

    def test_distinct_requests_and_tools(self):
        msg = {"tool_calls": [{"id": "call_0", "type": "function", "function": {"name": "save_label", "arguments": '{"label":"bicycle"}'}}]}
        response = json.dumps({"choices": [{"message": msg, "finish_reason": "tool_calls"}]}).encode()
        rc, sent, result = self.run_cli(["--streams", "6", "--tool", "--distinct", "--reps", "2",
                                         "--tokens", "512", "--temperature", "0.6"], response, 6)
        self.assertEqual((rc, len(sent), result[-1]["totals"]), (0, 12, {"ok": 12}))
        self.assertEqual(len({json.dumps(r) for r in sent}), 6)
        self.assertEqual(sent[0]["tools"], [check.TOOL])
        self.assertEqual((sent[0]["temperature"], sent[0]["max_tokens"]), (0.6, 512))


    def test_rejects_duplicate_json_keys_and_incomplete_tool_metadata(self):
        # Duplicate JSON key must fail validation
        dup = {"choices": [{"message": {"tool_calls": [{"id": "c1", "type": "function", "function": {
            "name": "save_label", "arguments": '{"label":"other","label":"bicycle"}'}}]}, "finish_reason": "tool_calls"}]}
        self.assertEqual(check.inspect([dup], False, True)["status"], "invalid_tool")
        # Missing id or type must fail validation
        no_id = {"choices": [{"message": {"tool_calls": [{"type": "function", "function": {
            "name": "save_label", "arguments": '{"label":"bicycle"}'}}]}, "finish_reason": "tool_calls"}]}
        self.assertEqual(check.inspect([no_id], False, True)["status"], "invalid_tool")
        no_type = {"choices": [{"message": {"tool_calls": [{"id": "c1", "function": {
            "name": "save_label", "arguments": '{"label":"bicycle"}'}}]}, "finish_reason": "tool_calls"}]}
        self.assertEqual(check.inspect([no_type], False, True)["status"], "invalid_tool")
        # Conflicting id across SSE chunks must raise ValueError
        conflict = [
            event({"tool_calls": [{"index": 0, "id": "c1", "type": "function", "function": {"name": "save_label", "arguments": '{"label":'}}]}),
            event({"tool_calls": [{"index": 0, "id": "c2", "function": {"arguments": '"bicycle"}'}}]}, "tool_calls"),
        ]
        with self.assertRaises(ValueError):
            check.inspect(conflict, True, True)
        # Duplicate outer JSON keys (non-streaming and SSE) must be rejected so hidden markers/wrong names cannot slip through.
        dup_content = (
            '{"choices":[{"message":{"content":"' + check.MARKERS[0] + '","content":"clean"},"finish_reason":"stop"}]}'
        ).encode("utf-8")
        rc, _, result = self.run_cli(["--streams", "1"], dup_content, 1)
        self.assertEqual((rc, result[-1]["totals"]), (1, {"request_or_protocol_error": 1}))
        dup_sse_name = (
            b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","type":"function",'
            b'"function":{"name":"wrong_tool","name":"save_label","arguments":"{\\"label\\":\\"bicycle\\"}"}}]},'
            b'"finish_reason":"tool_calls"}]}\n\ndata: [DONE]\n'
        )
        rc, _, result = self.run_cli(["--streams", "1", "--stream", "--tool"], dup_sse_name, 1)
        self.assertEqual((rc, result[-1]["totals"]), (1, {"request_or_protocol_error": 1}))


if __name__ == "__main__":
    unittest.main()
