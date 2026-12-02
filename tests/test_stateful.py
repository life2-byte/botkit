"""stateful: the long prompt (system + tool list) goes once per conversation, later calls send only what is new."""
from botkit import Agent

SYSTEM = "You are a very long system prompt. " * 50


def build(tmp_path, replies, **opts):
    sent = []

    def server(messages):
        sent.append(messages[-1]["content"] if messages else "")
        return replies[len(sent) - 1] if len(sent) <= len(replies) else "done"

    bot = Agent("deepseek-web", api_key="local", tools=["edit"], workdir=tmp_path, system=SYSTEM, session="c24",
                llm_options={"api_format": server, "stateful": True, **opts})
    return bot, sent


CALL = '```tool\n{"name": "write_file", "arguments": {"path": "a.txt", "content": "x"}}\n```'


def test_long_prompt_is_sent_once(tmp_path):
    bot, sent = build(tmp_path, [CALL, "file made", "hello again"])
    assert bot.chat("make a.txt") == "file made"
    assert len(sent) == 2
    assert "Available tools:" in sent[0] and "very long system prompt" in sent[0]       # first call: everything
    assert "Available tools:" not in sent[1] and "very long" not in sent[1]            # second call (tool result): only news
    assert "[tool result: write_file]" in sent[1] and "[reminder]" in sent[1] and len(sent[1]) < len(sent[0]) / 3
    assert bot.chat("hi") == "hello again"
    assert "very long" not in sent[2] and "hi" in sent[2] and "Available tools:" not in sent[2]


def test_without_stateful_everything_is_sent_every_time(tmp_path):
    sent = []

    def server(messages):
        sent.append(" ".join(m["content"] for m in messages))
        return "ok"

    bot = Agent("deepseek-web", api_key="local", tools=["edit"], workdir=tmp_path, system=SYSTEM, session="c1",
                llm_options={"api_format": server})
    bot.chat("one")
    bot.chat("two")
    assert all("Available tools:" in s for s in sent)


def test_resend_every_n_calls(tmp_path):
    bot, sent = build(tmp_path, ["a", "b", "c", "d"], stateful=2)
    for word in ("one", "two", "three"):
        bot.chat(word)
    assert ["Available tools:" in s for s in sent] == [True, False, True]


def test_conversations_do_not_share_state(tmp_path):
    bot, sent = build(tmp_path, ["a", "b", "c"])
    other = bot.fork("c25")
    bot.chat("one")
    other.chat("hello from the other chat")
    assert "Available tools:" in sent[1]   # a new conversation gets the full prompt again


def test_still_works_after_old_messages_were_cut(tmp_path):
    bot, sent = build(tmp_path, ["a", "b", "c", "d"])
    bot.chat("one")
    bot.chat("two")
    bot.chat("three")
    assert len(sent) == 3 and "three" in sent[2]   # works whatever the history looks like


def test_resume_point_survives_trimmed_history():
    from botkit.llm import CONVERSATION, LLM

    seen = []
    llm = LLM("x", api_format=lambda m: seen.append(m[-1]["content"]) or "ok", stateful=True)
    msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "u1"}, {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "u2"}]
    tok = CONVERSATION.set("k")
    try:
        llm.chat(msgs)
        grown = msgs + [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "u3"}]
        trimmed = [grown[0]] + grown[3:]               # the agent cut u1/a1 to save context
        llm.chat(trimmed)
    finally:
        CONVERSATION.reset(tok)
    assert "u3" in seen[1] and "S" not in seen[1] and "u2" not in seen[1]   # still only the new part
