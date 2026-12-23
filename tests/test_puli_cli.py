"""Unit tests (no model weights or MLX needed)."""

from __future__ import annotations

import json
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

from pathlib import Path
from tempfile import TemporaryDirectory

from puli_cli.cli import _build_parser
from puli_cli.loader import (
    AnswerExtractor,
    DEFAULT_DRAFT_DIR,
    DRAFT_REPO,
    is_draft_dir,
    resolve_draft_ref,
)
from puli_cli.server import PuliHandler, PuliHTTPServer


PIECES = [
    "<|start|>assistant",
    " to=self",
    "<|message|>",
    "Let me ",
    "think",
    ".<|eom|>",
    " to=user",
    "<|message|>",
    "Hello",
    " world",
    "<|eot|>",
]


def feed_pieces(extractor: AnswerExtractor):
    text = ""
    events = []
    for p in PIECES:
        text += p
        events.extend(extractor.feed(text))
    events.extend(extractor.finish(text))
    return events, text


class FakeRuntime:
    max_context = 4096
    guesses = 3

    def encode(self, messages, strength="low", add_generation_prompt=True):
        self.last_messages = messages
        self.last_strength = strength
        return [1, 2, 3]

    def stream(self, ids, max_tokens=2048, temperature=0.0):
        for i in range(len(PIECES)):
            if i >= max_tokens:
                return
            yield [i]

    def decode(self, ids):
        return "".join(PIECES[i] for i in ids)


class ExtractorTests(unittest.TestCase):
    def test_split_reasoning_and_content(self):
        events, _ = feed_pieces(AnswerExtractor())
        reasoning = "".join(d for c, d in events if c == "reasoning")
        content = "".join(d for c, d in events if c == "content")
        self.assertEqual(reasoning, "Let me think.")
        self.assertEqual(content, "Hello world")

    def test_no_partial_marker_in_reasoning(self):
        events, _ = feed_pieces(AnswerExtractor())
        reasoning = "".join(d for c, d in events if c == "reasoning")
        self.assertNotIn("to=user", reasoning)
        self.assertNotIn("<|", reasoning)

    def test_deltas_append_exactly(self):
        events, _ = feed_pieces(AnswerExtractor())
        self.assertTrue(all(d for _, d in events))
        text = "".join(d for _, d in events)
        self.assertIn("Let me think.", text)
        self.assertIn("Hello world", text)

    def test_real_puli_channel_format(self):
        # what puli_mlx.py actually emits after "<|start|>assistant":
        # leading " to=self<|message|>", then "<|eom|><|start|>assistant to=user<|message|>"
        pieces = [
            " to", "=self", "<|message|>", "Reason", "ing", ".",
            "<|eom|>", "<|start|>", "assistant", " to=user", "<|message|>",
            "An", "swer", "<|eot|>",
        ]
        ex = AnswerExtractor()
        events, text = [], ""
        for p in pieces:
            text += p
            events.extend(ex.feed(text))
        events.extend(ex.finish(text))
        reasoning = "".join(d for c, d in events if c == "reasoning")
        content = "".join(d for c, d in events if c == "content")
        self.assertEqual(reasoning, "Reasoning.")
        self.assertEqual(content, "Answer")

    def test_direct_answer_without_thinking(self):
        ex = AnswerExtractor()
        events, text = [], ""
        for p in [" to=user", "<|message|>", "Direct", " answer", "<|eot|>"]:
            text += p
            events.extend(ex.feed(text))
        events.extend(ex.finish(text))
        reasoning = "".join(d for c, d in events if c == "reasoning")
        content = "".join(d for c, d in events if c == "content")
        self.assertEqual(reasoning, "")
        self.assertEqual(content, "Direct answer")


class ServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fake = FakeRuntime()
        cls.httpd = PuliHTTPServer(("127.0.0.1", 0), PuliHandler)
        cls.httpd.runtime = cls.fake
        cls.httpd.infer_lock = threading.Lock()
        cls.httpd.default_strength = "low"
        cls.httpd.default_max_tokens = 512
        cls.httpd.verbose = False
        cls.port = cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.port}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def _post(self, path, payload):
        req = urllib.request.Request(
            self.base + path,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        return urllib.request.urlopen(req, timeout=10)

    def test_models_endpoint(self):
        with urllib.request.urlopen(self.base + "/v1/models", timeout=5) as r:
            data = json.loads(r.read())
        self.assertEqual(data["data"][0]["id"], "puli")

    def test_chat_completion_non_stream(self):
        with self._post(
            "/v1/chat/completions",
            {
                "model": "puli",
                "messages": [{"role": "user", "content": "hi"}],
                "reasoning_strength": "high",
            },
        ) as r:
            data = json.loads(r.read())
        msg = data["choices"][0]["message"]
        self.assertEqual(msg["content"], "Hello world")
        self.assertEqual(msg["reasoning_content"], "Let me think.")
        self.assertEqual(data["usage"]["completion_tokens"], len(PIECES))
        self.assertEqual(self.fake.last_strength, "high")

    def test_chat_completion_stream(self):
        with self._post(
            "/v1/chat/completions",
            {
                "model": "puli",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        ) as r:
            raw = r.read().decode()
        lines = [l[6:] for l in raw.splitlines() if l.startswith("data: ")]
        self.assertEqual(lines[-1], "[DONE]")
        content, reasoning = "", ""
        finish = None
        usage = None
        for line in lines[:-1]:
            obj = json.loads(line)
            if obj.get("usage"):
                usage = obj["usage"]
            for choice in obj.get("choices", []):
                delta = choice.get("delta", {})
                content += delta.get("content", "")
                reasoning += delta.get("reasoning_content", "")
                if choice.get("finish_reason"):
                    finish = choice["finish_reason"]
        self.assertEqual(content, "Hello world")
        self.assertEqual(reasoning, "Let me think.")
        self.assertEqual(finish, "stop")
        self.assertEqual(usage["completion_tokens"], len(PIECES))

    def test_bad_request_returns_400(self):
        req = urllib.request.Request(
            self.base + "/v1/chat/completions",
            data=b'{"messages": []}',
            headers={"Content-Type": "application/json"},
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req, timeout=5)
        self.assertEqual(ctx.exception.code, 400)

    def test_unknown_route_returns_404(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(self.base + "/nope", timeout=5)
        self.assertEqual(ctx.exception.code, 404)


class DownloadParserTests(unittest.TestCase):
    def test_download_defaults(self):
        args = _build_parser().parse_args(["download"])
        self.assertFalse(args.draft)
        self.assertFalse(args.draft_only)
        self.assertEqual(args.repo, "LoyalAI/Loyal-Puli-30B")
        self.assertEqual(args.local_dir, "puli")
        self.assertEqual(args.draft_repo, DRAFT_REPO)
        self.assertEqual(args.draft_dir, DEFAULT_DRAFT_DIR)

    def test_download_draft_only(self):
        args = _build_parser().parse_args(
            ["download", "--draft-only", "--mirror", "https://hf-mirror.com", "--draft-dir", "/tmp/dflash"]
        )
        self.assertTrue(args.draft_only)
        self.assertEqual(args.mirror, "https://hf-mirror.com")
        self.assertEqual(args.draft_dir, "/tmp/dflash")

    def test_ask_serves_accept_draft_and_mirror(self):
        for cmd in ("ask", "serve"):
            extra = ["hello"] if cmd == "ask" else []
            args = _build_parser().parse_args([cmd, *extra, "--draft", "--mirror", "https://hf-mirror.com"])
            self.assertEqual(args.draft, DRAFT_REPO)
            self.assertEqual(args.mirror, "https://hf-mirror.com")


class DraftResolveTests(unittest.TestCase):
    def test_local_puli_dflash_dir_is_used_automatically(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir = root / "puli"
            draft_dir = root / DEFAULT_DRAFT_DIR
            model_dir.mkdir()
            draft_dir.mkdir()
            (draft_dir / "config.json").write_text("{}")
            (draft_dir / "model.safetensors").write_bytes(b"")
            self.assertTrue(is_draft_dir(draft_dir))
            self.assertEqual(resolve_draft_ref(DRAFT_REPO, model_dir), str(draft_dir))

    def test_repo_id_kept_when_no_local_copy(self):
        with TemporaryDirectory() as tmp:
            model_dir = Path(tmp) / "puli"
            model_dir.mkdir()
            cwd = Path.cwd()
            import os

            os.chdir(tmp)
            try:
                self.assertEqual(resolve_draft_ref(DRAFT_REPO, model_dir), DRAFT_REPO)
            finally:
                os.chdir(cwd)

    def test_explicit_path_or_repo_passthrough(self):
        with TemporaryDirectory() as tmp:
            model_dir = Path(tmp) / "puli"
            model_dir.mkdir()
            self.assertEqual(resolve_draft_ref("/custom/dflash", model_dir), "/custom/dflash")


if __name__ == "__main__":
    unittest.main()
