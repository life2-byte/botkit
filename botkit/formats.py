"""api_format: talk to a server that is NOT OpenAI chat-completions, without writing a translator server.

Three ways (pass it as `api_format=` / `llm_options={"api_format": ...}`):

    api_format=None or "openai"      the default: OpenAI chat-completions (OpenAI, Groq, Gemini, DeepSeek, Ollama, ...)

    api_format=my_function           your own Python function. It gets the messages and returns the reply text:
                                         def my_function(messages): return requests.post(...).json()["reply"]

    api_format={...}                 a description of a simple JSON-in / JSON-out server (works from settings/JSON too):
                                         {"url": "/chat/simple",              # added to base_url (or a full http(s) URL)
                                          "body": {"prompt": "{prompt}"},      # what to send
                                          "reply": "reply"}                    # where the answer is in the JSON

    Placeholders in "body" / "headers": {prompt} = the last message, {text} = the whole conversation as text,
    {messages} = the message list (when it is the whole value), {model}, {conversation_id}.
    "reply" is a dotted path: "reply", "data.text", "choices[0].message.content", "content[0].text".
    Optional: "method" (default POST), "headers", "error" (path of an error text in the JSON), "auth": "bearer"
    (send the api key as Authorization: Bearer ...; default: only when an api_key is set).

With a custom format the model has no `tools` field to use, so tools are described in the prompt (tool_mode="prompt").
"""
from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from typing import Any, Callable

from .errors import LLMError

DUMMY_KEYS = {"", "none", "local", "dummy"}
LONG_WAIT = 60.0


def dig(data: Any, path: str) -> Any:
    """'choices[0].message.content' -> data['choices'][0]['message']['content']. Raises KeyError/IndexError/TypeError."""
    cur = data
    for part in [p for p in re.split(r"\.|(?=\[)", path) if p]:
        m = re.fullmatch(r"\[(\d+)\]", part)
        cur = cur[int(m.group(1))] if m else cur[part]
    return cur


def _fill(obj: Any, v: dict[str, Any]) -> Any:
    if isinstance(obj, str):
        if obj == "{messages}":
            return v["messages"]
        for key in ("prompt", "text", "model", "conversation_id"):
            obj = obj.replace("{" + key + "}", str(v[key]))
        return obj
    if isinstance(obj, dict):
        return {k: _fill(x, v) for k, x in obj.items()}
    if isinstance(obj, list):
        return [_fill(x, v) for x in obj]
    return obj


def _text_of(content: Any) -> str:
    if isinstance(content, list):  # [{"type": "text", "text": "..."}]
        return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return "" if content is None else str(content)


class HttpFormat:
    """Calls a JSON-in / JSON-out server described by a spec dict (see the module doc)."""

    def __init__(self, spec: dict, *, base_url: str | None, api_key: str | None, model: str,
                 timeout: float = 60.0, max_retries: int = 4,
                 conversation_header: str | None = None, conversation_field: str | None = None) -> None:
        unknown = set(spec) - {"url", "method", "body", "headers", "reply", "error", "auth"}
        if unknown:
            raise LLMError(f"api_format: unknown key(s) {sorted(unknown)}. Allowed: url, method, body, headers, reply, error, auth.",
                           kind="bad_request")
        url = str(spec.get("url") or "")
        if url.startswith(("http://", "https://")):
            self.url = url
        elif base_url:
            self.url = base_url.rstrip("/") + ("/" + url.lstrip("/") if url else "")
        else:
            raise LLMError("api_format needs a base_url (BASE_URL) or a full http(s) 'url'.", kind="bad_request")
        self.method = str(spec.get("method", "POST")).upper()
        self.body = spec.get("body", {"prompt": "{prompt}"})
        self.headers = dict(spec.get("headers") or {})
        self.reply = str(spec.get("reply", "reply"))
        self.error = spec.get("error")
        self.api_key = api_key
        self.auth = spec.get("auth", "bearer" if (api_key or "").strip().lower() not in DUMMY_KEYS else None)
        self.model = model
        self.conversation_header = conversation_header  # same options as the OpenAI path: header / body field with the chat id
        self.conversation_field = conversation_field
        self.timeout = timeout
        self.max_retries = max_retries
        self._sleep = time.sleep

    def call(self, messages: list[dict], conversation_id: str | None = None) -> str:
        last = next((m for m in reversed(messages) if m.get("role") != "system"), messages[-1] if messages else {})
        v = {
            "prompt": _text_of(last.get("content")),
            "text": "\n\n".join(f"{m.get('role')}: {_text_of(m.get('content'))}" for m in messages),
            "messages": messages, "model": self.model, "conversation_id": conversation_id or "",
        }
        headers = {"Content-Type": "application/json", **_fill(self.headers, v)}
        if self.auth == "bearer" and self.api_key:
            headers.setdefault("Authorization", f"Bearer {self.api_key}")
        if conversation_id and self.conversation_header:
            headers.setdefault(self.conversation_header, str(conversation_id))
        body = _fill(self.body, v)
        if conversation_id and self.conversation_field and isinstance(body, dict):
            body.setdefault(self.conversation_field, str(conversation_id))
        data = json.dumps(body, ensure_ascii=False).encode("utf-8") if self.method != "GET" else None
        failure: LLMError | None = None
        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(self.url, data=data, headers=headers, method=self.method)
            delay = min(2.0**attempt, 20.0)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:  # noqa: S310 - the URL is the user's own setting
                    return self._read(resp.read())
            except urllib.error.HTTPError as e:
                err = self._http_error(e)
                if err.kind in ("auth", "not_found", "bad_request", "quota") or (err.kind == "rate_limit" and (err.retry_after or 0) > LONG_WAIT):
                    raise err from e
                failure, delay = err, min(err.retry_after or delay, 30.0)
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
                failure = LLMError(f"Could not reach {self.url}: {getattr(e, 'reason', e)}. Is the server running?", kind="network")
            if attempt < self.max_retries:
                self._sleep(delay)
        assert failure is not None
        raise LLMError(f"Request to {self.url} failed after {self.max_retries + 1} attempts: {failure}", kind=failure.kind,
                       retry_after=failure.retry_after) from None

    def _read(self, raw: bytes) -> str:
        text = raw.decode("utf-8", errors="replace")
        try:
            data = json.loads(text)
        except ValueError:
            if self.reply in ("", "."):
                return text  # plain-text server
            raise LLMError(f"{self.url} did not answer with JSON (it said: {text[:150]!r}). "
                           "Set reply='' in api_format if the server answers with plain text.", kind="bad_format") from None
        if self.reply in ("", "."):
            return _text_of(data)
        try:
            return _text_of(dig(data, self.reply))
        except (KeyError, IndexError, TypeError):
            seen = f"keys: {sorted(data)}" if isinstance(data, dict) else f"a {type(data).__name__}"
            raise LLMError(f"The answer from {self.url} has no '{self.reply}' ({seen}). Fix 'reply' in api_format.",
                           kind="bad_format") from None

    def _http_error(self, e: urllib.error.HTTPError) -> LLMError:
        body = ""
        try:
            body = e.read().decode("utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass
        detail = body[:300]
        if self.error:
            try:
                detail = _text_of(dig(json.loads(body), str(self.error))) or detail
            except Exception:  # noqa: BLE001
                pass
        retry = None
        try:
            retry = float(e.headers.get("Retry-After")) if e.headers.get("Retry-After") else None
        except ValueError:
            retry = None
        code = e.code
        if code in (401, 403):
            return LLMError(f"Authentication failed ({code}) at {self.url}: {detail}", kind="auth")
        if code == 404:
            return LLMError(f"{self.url} answered 404 (no such address). Check BASE_URL and the 'url' in api_format. {detail}", kind="not_found")
        if code == 402:
            return LLMError(f"Payment/credit problem (402) at {self.url}: {detail}", kind="quota")
        if code == 429:
            return LLMError(f"Rate limit (429) at {self.url}: {detail}", kind="rate_limit", retry_after=retry)
        if 400 <= code < 500:
            return LLMError(f"Bad request ({code}) at {self.url}: {detail}", kind="bad_request")
        return LLMError(f"Server error ({code}) at {self.url}: {detail}", kind="server", retry_after=retry)


def make_adapter(api_format: Any, **kw: Any) -> Callable[[list[dict], str | None], str] | None:
    """None/"openai" -> None (normal path); a function -> wrapped; a dict -> HttpFormat(...).call."""
    if api_format is None or (isinstance(api_format, str) and api_format.lower() == "openai"):
        return None
    if not isinstance(api_format, dict):
        kw = {}  # a function gets only the messages; the header/field options belong to the dict format
    if isinstance(api_format, dict):
        return HttpFormat(api_format, **kw).call
    if callable(api_format):
        def run(messages: list[dict], conversation_id: str | None = None) -> str:
            try:
                out = api_format(messages)
            except LLMError:
                raise
            except Exception as e:  # noqa: BLE001
                raise LLMError(f"Your api_format function failed: {type(e).__name__}: {e}", kind="server") from e
            if isinstance(out, dict):
                out = out.get("content", out.get("reply", ""))
            return _text_of(out)

        return run
    raise LLMError("api_format must be 'openai', a function(messages) -> text, or a dict describing the server.", kind="bad_request")
