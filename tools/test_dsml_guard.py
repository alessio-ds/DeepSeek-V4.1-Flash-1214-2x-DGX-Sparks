"""Offline checks. Run python3 tools/test_dsml_guard.py."""
import unittest
from unittest.mock import Mock

from dsml_guard import guarded_chat

TOOLS = [{"type": "function", "function": {"name": "search", "parameters": {"type": "object"}}}]
BODY = {"messages": [{"role": "user", "content": "Look it up"}], "tools": TOOLS}
RAW = '<｜DSML｜ calls>\n<｜DSML｜ invoke name="unavailable">\n</｜DSML｜ invoke>\n</｜DSML｜ calls>'


def response(text, calls=None):
    message = {"role": "assistant", "content": text, "tool_calls": calls}
    return {"choices": [{"message": message, "finish_reason": "tool_calls" if calls else "stop"}]}


def chunk(delta, finish=None):
    return {"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}


class GuardTests(unittest.TestCase):
    def test_none_stays_none(self):
        body = dict(BODY, tool_choice="none")
        send = Mock(side_effect=[response(RAW), response("No results")])
        reply = guarded_chat(body, send, retry=True)
        self.assertEqual(reply.data, response("No results"))
        self.assertTrue(reply.retried)
        self.assertFalse(reply.suppressed)
        second = send.call_args.args[0]
        self.assertEqual(second["tool_choice"], "none")
        self.assertEqual(second["tools"], TOOLS)
        self.assertEqual(len(body["messages"]), 1)
        self.assertNotIn(RAW, str(second))

    def test_default_no_retry(self):
        send = Mock(return_value=response(RAW))
        reply = guarded_chat(BODY, send)
        send.assert_called_once_with(BODY)
        self.assertTrue(reply.suppressed)
        self.assertEqual(reply.data, response(""))

    def test_stream_split_at_every_boundary(self):
        for i in range(len(RAW)):
            with self.subTest(split=i):
                usage = {"choices": [], "usage": {"completion_tokens": 42}}
                frames = [chunk({"content": "Before " + RAW[:i]}),
                          chunk({"content": RAW[i:]}), chunk({}, "stop"), usage]
                send = Mock(return_value=iter(frames))
                reply = guarded_chat(dict(BODY, stream=True), send, retry=True)
                send.assert_called_once()
                self.assertTrue(reply.suppressed)
                self.assertEqual(reply.data[0], chunk({"content": "Before "}))
                self.assertEqual(reply.data[1], chunk({"content": ""}))
                self.assertEqual(reply.data[-2:], [chunk({}, "stop"), usage])

    def test_truncated_call_and_bounded_retry(self):
        send = Mock(side_effect=[[chunk({"content": RAW[:30]}, "length")],
                                 [chunk({"content": RAW}, "stop")]])
        reply = guarded_chat(dict(BODY, stream=True), send, retry=True)
        self.assertEqual(send.call_count, 2)
        self.assertTrue(reply.suppressed and reply.retried)
        self.assertEqual(reply.data, [chunk({"content": ""}, "stop")])

    def test_native_call_never_replayed(self):
        calls = [{"function": {"name": "search", "arguments": '{"q":"<｜DSML｜ calls>"}'}}]
        send = Mock(return_value=[chunk({"tool_calls": calls}), chunk({"content": RAW}, "tool_calls")])
        reply = guarded_chat(dict(BODY, stream=True), send, retry=True)
        send.assert_called_once()
        self.assertEqual(reply.data[0], chunk({"tool_calls": calls}))
        self.assertEqual(reply.data[1], chunk({"content": ""}, "tool_calls"))

    def test_normal_answer_unchanged(self):
        text = "DSML, 2 < 3 and <div> are fine."
        self.assertEqual(guarded_chat(BODY, lambda _: response(text)).data, response(text))

    def test_stream_retry_replaces_first_attempt(self):
        send = Mock(side_effect=[[chunk({"content": RAW}, "stop")],
                                 [chunk({"content": "OK"}, "stop")]])
        reply = guarded_chat(dict(BODY, stream=True), send, retry=True)
        self.assertEqual(reply.data, [chunk({"content": "OK"}, "stop")])
        self.assertFalse(reply.suppressed)
        self.assertTrue(reply.retried)

    def test_suppression_preserves_native_response(self):
        calls = [{"function": {"name": "search", "arguments": "{}"}}]
        send = Mock(return_value=response(RAW, calls))
        reply = guarded_chat(BODY, send, retry=True)
        send.assert_called_once()
        self.assertEqual(reply.data, response("", calls))

    def test_error_frame_is_not_retried(self):
        send = Mock(return_value=[{"error": {"message": "upstream error"}}])
        with self.assertRaisesRegex(ValueError, "error response"):
            guarded_chat(dict(BODY, stream=True), send, retry=True)
        send.assert_called_once()

    def test_incomplete_stream_is_not_retried(self):
        send = Mock(return_value=[chunk({"content": RAW})])
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            guarded_chat(dict(BODY, stream=True), send, retry=True)
        send.assert_called_once()


if __name__ == "__main__":
    unittest.main()
