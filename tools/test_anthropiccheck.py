"""Offline tests for tools/anthropiccheck.py chunked authentication & TLS handling."""
import http.client
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import anthropiccheck as ac  # noqa: E402


class FakeConn:
    def __init__(self, scheme, host, port, timeout=None):
        self.scheme = scheme
        self.host = host
        self.port = port
        self.timeout = timeout
        self.request = None
        self.headers = {}
        self.sent = b""
        self.closed = False

    def putrequest(self, method, path):
        self.request = (method, path)

    def putheader(self, k, v):
        self.headers[k] = v

    def endheaders(self):
        pass

    def send(self, data):
        self.sent += data

    def getresponse(self):
        class Resp:
            status = 200
            def read(self):
                return b'{"content":[{"type":"text","text":"chunked ok"}]}'
        return Resp()

    def close(self):
        self.closed = True


class AnthropicChunkedTests(unittest.TestCase):
    def run_post(self, url, api_key="", raw=b'{"ok":1}'):
        created = []

        def make_http(host, port, timeout=None):
            c = FakeConn("http", host, port, timeout)
            created.append(c)
            return c

        def make_https(host, port, timeout=None):
            c = FakeConn("https", host, port, timeout)
            created.append(c)
            return c

        with patch.object(http.client, "HTTPConnection", side_effect=make_http), \
             patch.object(http.client, "HTTPSConnection", side_effect=make_https):
            status, body = ac.post_chunked(url, raw, ac.HEADERS, api_key=api_key, timeout=30)
        self.assertEqual(len(created), 1)
        self.assertTrue(created[0].closed)
        return status, body, created[0]

    def test_http_keyed_and_unkeyed(self):
        status, _, c = self.run_post("http://127.0.0.1:8888/v1/messages", api_key="secret-k")
        self.assertEqual((status, c.scheme, c.host, c.port), (200, "http", "127.0.0.1", 8888))
        self.assertEqual(c.request, ("POST", "/v1/messages"))
        self.assertEqual(c.headers["Authorization"], "Bearer secret-k")
        self.assertEqual(c.headers["Transfer-Encoding"], "chunked")
        self.assertEqual(c.sent, b'8\r\n{"ok":1}\r\n0\r\n\r\n')

        _, _, c2 = self.run_post("http://127.0.0.1:8888/v1/messages", api_key="")
        self.assertNotIn("Authorization", c2.headers)

    def test_https_never_downgrades_to_plaintext_http(self):
        _, _, c1 = self.run_post("https://example.invalid/v1/messages", api_key="secret-k")
        self.assertEqual((c1.scheme, c1.host, c1.port, c1.request), ("https", "example.invalid", 443, ("POST", "/v1/messages")))
        self.assertEqual(c1.headers["Authorization"], "Bearer secret-k")

        _, _, c2 = self.run_post("https://example.invalid:8443/prefix/v1/messages", api_key="secret-k")
        self.assertEqual((c2.scheme, c2.host, c2.port, c2.request), ("https", "example.invalid", 8443, ("POST", "/prefix/v1/messages")))

    def test_ipv6_and_invalid_scheme(self):
        _, _, c = self.run_post("http://[::1]:8888/v1/messages", api_key="k")
        self.assertEqual((c.scheme, c.host, c.port), ("http", "::1", 8888))
        with self.assertRaises(ValueError):
            self.run_post("ftp://example.invalid/v1/messages", api_key="k")


if __name__ == "__main__":
    unittest.main()
