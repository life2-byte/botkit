"""api_format: other server formats, and clear errors for a wrong URL / wrong format."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from botkit import Agent
from botkit.errors import LLMError
from botkit.formats import dig
from botkit.llm import LLM

SEEN = []


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, obj, headers=None):
        raw = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(raw)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        SEEN.append((self.path, body, self.headers.get("X-Conversation-Id")))
        if self.path == "/chat/simple":
            return self._send(200, {"reply": "echo: " + body["prompt"][:40]})
        if self.path == "/anthropic/chat/completions":  # JSON, but not OpenAI format
            return self._send(200, {"type": "message", "content": [{"type": "text", "text": "hi"}]})
        if self.path == "/limit":
            return self._send(429, {"error": "slow down"}, {"Retry-After": "500"})
        return self._send(404, {"detail": "Not Found"})


@pytest.fixture(scope="module")
def server():
    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


def test_dig():
    assert dig({"a": {"b": [{"c": 5}]}}, "a.b[0].c") == 5
    assert dig([{"x": 1}], "[0].x") == 1


def test_dict_format_talks_to_prompt_reply_server(server):
    llm = LLM("deepseek-web", base_url=server, api_key="local", api_format={"url": "/chat/simple", "body": {"prompt": "{prompt}"}, "reply": "reply"})
    out = llm.chat([{"role": "system", "content": "s"}, {"role": "user", "content": "What is my name?"}])
    assert out["content"] == "echo: What is my name?"
    assert SEEN[-1][1] == {"prompt": "What is my name?"}


def test_conversation_id_header_still_sent(server):
    from botkit.llm import CONVERSATION

    llm = LLM("x", base_url=server, api_key="local", api_format={"url": "/chat/simple", "headers": {"X-Conversation-Id": "{conversation_id}"}})
    tok = CONVERSATION.set("77")
    try:
        llm.chat([{"role": "user", "content": "hi"}])
    finally:
        CONVERSATION.reset(tok)
    assert SEEN[-1][2] == "77"


def test_function_format_and_prompt_mode_tools(tmp_path):
    calls = []

    def my_server(messages):
        calls.append(messages)
        if len(calls) == 1:
            return '```tool\n{"name": "write_file", "arguments": {"path": "a.txt", "content": "hello"}}\n```'
        return "done"

    bot = Agent("deepseek-web", api_key="local", tools=["edit"], workdir=tmp_path, llm_options={"api_format": my_server})
    assert bot.chat("make a.txt") == "done"
    assert (tmp_path / "a.txt").read_text() == "hello"
    assert bot.llm.tool_mode == "prompt"  # a custom format forces tools into the prompt


def test_function_errors_become_llm_error():
    def boom(messages):
        raise RuntimeError("kaput")

    with pytest.raises(LLMError, match="kaput"):
        LLM("x", api_format=boom).chat([{"role": "user", "content": "hi"}])


def test_unknown_reply_path_names_the_keys(server):
    llm = LLM("x", base_url=server, api_format={"url": "/chat/simple", "reply": "nope"})
    with pytest.raises(LLMError, match="keys") as e:
        llm.chat([{"role": "user", "content": "hi"}])
    assert e.value.kind == "bad_format"


def test_404_names_the_address_and_does_not_retry(server):
    llm = LLM("x", base_url=server, api_format={"url": "/missing"}, max_retries=3)
    n = len(SEEN)
    with pytest.raises(LLMError, match="/missing") as e:
        llm.chat([{"role": "user", "content": "hi"}])
    assert e.value.kind == "not_found" and len(SEEN) == n + 1


def test_long_rate_limit_is_not_waited_for(server):
    llm = LLM("x", base_url=server, api_format={"url": "/limit"}, max_retries=3)
    n = len(SEEN)
    with pytest.raises(LLMError) as e:
        llm.chat([{"role": "user", "content": "hi"}])
    assert e.value.kind == "rate_limit" and e.value.retry_after == 500 and len(SEEN) == n + 1


def test_openai_client_on_wrong_route_gives_helpful_404(server):
    llm = LLM("deepseek-web", base_url=server + "/nothing-here", api_key="local", max_retries=0)
    with pytest.raises(LLMError) as e:
        llm.chat([{"role": "user", "content": "hi"}])
    assert e.value.kind == "not_found" and "BASE_URL" in str(e.value) and "/nothing-here/chat/completions" in str(e.value)


def test_openai_client_on_other_json_format_says_bad_format(server):
    llm = LLM("deepseek-web", base_url=server + "/anthropic", api_key="local", max_retries=0)
    with pytest.raises(LLMError, match="not in OpenAI") as e:
        llm.chat([{"role": "user", "content": "hi"}])
    assert e.value.kind == "bad_format" and "api_format" in str(e.value)


def test_base_url_with_chat_completions_is_fixed(server):
    llm = LLM("x", base_url=server + "/chat/completions", api_key="k")
    assert str(llm._client.base_url).rstrip("/").endswith(server.split("//")[1])
    assert "chat/completions" not in str(llm._client.base_url)


def test_bad_api_format_value():
    with pytest.raises(LLMError, match="api_format"):
        LLM("x", api_format=42)
    with pytest.raises(LLMError, match="unknown key"):
        LLM("x", base_url="http://x", api_format={"urll": "/a"})


def test_default_is_unchanged():
    llm = LLM("openai:gpt-4o", api_key="k")
    assert llm._adapter is None and llm._client is not None and llm.tool_mode == "native"


def test_conversation_header_option_reaches_dict_format(server):
    """LLM_OPTIONS conversation_header must work together with api_format (it used to be sent only on the OpenAI path)."""
    from botkit.llm import CONVERSATION

    llm = LLM("x", base_url=server, api_key="local", conversation_header="X-Conversation-Id",
              api_format={"url": "/chat/simple", "body": {"prompt": "{prompt}"}, "reply": "reply"})
    tok = CONVERSATION.set("24")
    try:
        llm.chat([{"role": "user", "content": "hi"}])
        llm.chat([{"role": "user", "content": "again"}])
    finally:
        CONVERSATION.reset(tok)
    assert [x[2] for x in SEEN[-2:]] == ["24", "24"]


def test_conversation_field_option_goes_into_body(server):
    from botkit.llm import CONVERSATION

    llm = LLM("x", base_url=server, api_key="local", conversation_field="conversation_id",
              api_format={"url": "/chat/simple", "body": {"prompt": "{prompt}"}})
    tok = CONVERSATION.set("9")
    try:
        llm.chat([{"role": "user", "content": "hi"}])
    finally:
        CONVERSATION.reset(tok)
    assert SEEN[-1][1] == {"prompt": "hi", "conversation_id": "9"}


def test_function_format_ignores_header_options():
    llm = LLM("x", conversation_header="X-C", api_format=lambda m: "ok")
    assert llm.chat([{"role": "user", "content": "hi"}])["content"] == "ok"
