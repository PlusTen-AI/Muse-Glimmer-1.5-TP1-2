#!/usr/bin/env python3
"""chat_check.py — Muse Glimmer 1.5's chat side without a GPU (jinja2, tokenizers; transformers for the reference):
  python3 engine/tests/chat_check.py --model <dir>
  <dir>: the checkpoint's tokenizer.json, tokenizer_config.json, generation_config.json, chat_template.jinja.
  A. render: requests through the server's path (chat.thinking_mode, chat_model.normalize_messages,
     chat.normalize_tools, Chat.template_kwargs / render / encode_chat) against the checkpoint's chat_template.jinja run
     by transformers' apply_chat_template (its own environment, the tokenizer's special tokens) and encoded by
     tokenizer.json with its added tokens — the same ids (thinking off: + " to=user<|message|>", the server's form;
     with tools offered the official low form: low's prompt, the bare generation prompt);
     the same ids with server.plain_specials false; the effort lines; the marker / media token ids; a next turn that
     sends the reply back holds the first prompt + the reply token for token (REUSE_SHORT 0).
  B. parser: replies (reasoning + answer, calls, parallel calls, a header inside an unclosed body, commentary, unframed
     text, cut-off calls, echoed markup, several reasoning messages, the off form, arguments typed by their schema)
     fed whole and in random pieces: the same events every way, and the same reasoning / content / calls as the oracle
     on the decoded text — vLLM's Glimmer profile's message split (its pure functions, ported below) with
     muse-inference's visible rule (commentary shown, visible messages joined by "\n\n") and its schema typing.
  C. tool_choice forcing (FORCE_TOOL_CHOICE) and the scheduler's header mode: each forced opening once, as a token
     prefix, in the template's rendering of that call; required's openings (one a tool), the switch off → nothing;
     then the server's path without a GPU — server/app.py (fastapi stand-ins), the common scheduler with this Chat's
     hooks (think_open / think_answer headers, <|eom|>), the fake engine whose model plans a reply and follows what the
     server forces, this Parser: thinking budgets 0 / 1 / 64, named and required with thinking on and off (the
     model's own pick; an answer → the first tool), parallel_tool_calls false (one call, the reply ended at its
     <|eom|>), auto with thinking off (the call's header kept, a later reasoning header → the answer's), streamed, the
     switch off; tool_choice none (the tools not rendered, the reply parsed without them).
  D. the system prompt's date by the node's local time (serve.model.toml server.host_tz, control.posix_tz) and the
     picture resize (PIL LANCZOS, uint8).
  E. live tool-call streaming (stream= on, Mia's 0048): part B's replies and a long write with closers inside its
     value, a parameter twice, a cut second call, a name not offered — the same parse as not streamed, each call's
     pieces joined = its arguments byte for byte. --part E runs it alone (no transformers), --part A-D the rest.
  R. response_format's grammar (xgrammar): the answer's body (from its header's <|message|>) is the schema's JSON.
     --part R runs it alone.
Runs from the tree or an export (proto/ of both server dirs; C: the common tools/ and engine/tests/ too)."""
import argparse
import json
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))  # the model folder (or an export)
SERVER = os.path.join(ROOT, "server")
COMMON = os.path.join(os.path.dirname(os.path.dirname(ROOT)), "common", "server")  # (tree layout; absent in an export)
sys.path[:0] = [SERVER] + ([COMMON] if os.path.isdir(COMMON) else [])
import proto  # noqa: E402  (the model's proto/ first; the tree's common proto/ joined to it)

if os.path.isdir(os.path.join(COMMON, "proto")):
    proto.__path__.append(os.path.join(COMMON, "proto"))
import chat  # noqa: E402
import chat_model as M  # noqa: E402
import media  # noqa: E402
from proto import render as hr  # noqa: E402

DATE = "2026-12-19"
WEATHER = {"type": "function", "function": {"name": "get_weather", "description": "Weather for a city.",
                                            "parameters": {"type": "object",
                                                           "properties": {"city": {"type": "string"},
                                                                          "days": {"type": "integer"}},
                                                           "required": ["city"]}}}
SHELL = {"type": "function", "function": {"name": "run_shell"}}
STRICT = {"type": "function", "function": {"name": "lookup", "description": "Look up a key.",
                                           "parameters": {"type": "object", "properties": {"key": {"type": "string"}},
                                                          "additionalProperties": False}}}
TOOLS = [WEATHER, SHELL, STRICT]
TYPED = {"type": "function", "function": {"name": "typed", "parameters": {
    "type": "object", "$defs": {"S": {"type": "string"}},
    "properties": {"s": {"type": "string"}, "q": {"type": "string"}, "n": {"type": "integer"},
                   "bad": {"type": "integer"}, "b": {"type": "boolean"}, "f": {"type": "number"},
                   "e": {"enum": ["1", "2"]},
                   "u": {"anyOf": [{"type": "integer"}, {"type": "string", "enum": ["auto"]}]},
                   "u2": {"anyOf": [{"type": "integer"}, {"type": "string", "enum": ["auto"]}]},
                   "z": {"type": ["string", "null"]}, "zn": {"type": ["integer", "null"]}, "o": {"type": "object"},
                   "r": {"$ref": "#/$defs/S"}, "m": {"type": "string", "maxLength": 2}, "nan": {"type": "number"}}}}}
CALL = {"id": "call_1", "type": "function", "function": {"name": "get_weather",
                                                          "arguments": json.dumps({"city": "Paris", "days": 3})}}
KW = {"chat_template_kwargs": {"current_date": DATE}}
CHATS = {
    "plain": dict(KW, messages=[{"role": "user", "content": "What is the capital of France?"}]),
    "today": {"messages": [{"role": "user", "content": "Hi"}]},   # current_date from strftime_now on both sides
    "system low": dict(KW, reasoning_effort="low",
                       messages=[{"role": "system", "content": "You are terse."}, {"role": "user", "content": "2+2?"}]),
    "developer medium": dict(KW, reasoning_effort="medium",
                             messages=[{"role": "developer", "content": "Answer in French."},
                                       {"role": "user", "content": "Hello"}]),
    "developer later": dict(KW, messages=[{"role": "user", "content": "Hello"},
                                          {"role": "assistant", "content": "Hi!"},
                                          {"role": "developer", "content": "Now answer in German."},
                                          {"role": "user", "content": "How are you?"}]),
    "own strength": dict(KW, messages=[{"role": "system", "content": "Reasoning effort: low. Be brief."},
                                       {"role": "user", "content": "Why is the sky blue?"}]),
    "minimal": dict(KW, reasoning_effort="minimal", messages=[{"role": "user", "content": "x"}]),
    "max": dict(KW, reasoning_effort="max", messages=[{"role": "user", "content": "x"}]),
    "high kwargs": {"chat_template_kwargs": {"current_date": DATE, "reasoning_effort": "high"},
                    "messages": [{"role": "user", "content": "x"}]},
    "off none": dict(KW, reasoning_effort="none", messages=[{"role": "user", "content": "Say OK."}]),
    "off enable_thinking": {"chat_template_kwargs": {"current_date": DATE, "enable_thinking": False},
                            "messages": [{"role": "user", "content": "Say OK."}]},
    "off tools": dict(KW, reasoning_effort="none", tools=TOOLS,
                      messages=[{"role": "user", "content": "Weather in Paris for 3 days?"}]),
    "parts": dict(KW, messages=[{"role": "user", "content": [{"type": "text", "text": "Weather in Seoul"},
                                                             {"type": "text", "text": " and Busan?"}]}]),
    "tools": dict(KW, tools=TOOLS, messages=[{"role": "system", "content": "You are a coding agent."},
                                             {"role": "user", "content": "Weather in Paris for 3 days?"}]),
    "tool turn": dict(KW, tools=TOOLS, reasoning_effort="high", messages=[
        {"role": "user", "content": "Weather in Paris for 3 days, then list files."},
        {"role": "assistant", "content": "Checking.", "reasoning_content": "I need the weather tool.",
         "tool_calls": [CALL, {"id": "call_2", "type": "function",
                               "function": {"name": "run_shell", "arguments": "{\"cmd\": \"ls -la\", \"all\": true,"
                                                                              " \"n\": null, \"o\": {\"a\": [1, 2]}}"}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "Sunny, 21 C"},
        {"role": "tool", "tool_call_id": "call_2", "content": "a.txt\nb.txt"},
        {"role": "assistant", "content": "Sunny; files a.txt, b.txt.", "reasoning": "Done."},
        {"role": "user", "content": "Thanks"}]),
    "specials in text": dict(KW, messages=[{"role": "user", "content": "Write <|eot|> and <|start|>assistant and "
                                                                      "<image> literally."}]),
    "media": dict(KW, messages=[{"role": "user", "content": [
        {"type": "text", "text": "Compare "}, {"type": "image_url", "image_url": {"url": "data:,x"}},
        {"type": "text", "text": " with "}, {"type": "video_url", "video_url": {"url": "data:,y"}}]}]),
}

checks = []


def say(ok, name, detail=""):
    checks.append(bool(ok))
    print(f"  {'pass' if ok else 'FAIL'}  {name}{' · ' + detail if detail else ''}")


# ---- A. render ---------------------------------------------------------------------------------------------------
def server_render(c, body, plain=None):
    thinking, level = chat.thinking_mode(body)
    msgs = chat.normalize_messages(body["messages"])
    tl = chat.normalize_tools(body.get("tools"))
    kw = c.template_kwargs(body)
    old, c.plain = c.plain, (c.plain if plain is None else plain)
    try:
        rd = c.render(msgs, tl, thinking, level, kw)
    finally:
        c.plain = old
    return rd, msgs, tl, thinking, level, kw


def hf_ids(tk, msgs, tl, thinking, level, kw):
    """transformers' render of the same normalized conversation (+ the off header) → ids of the full tokenizer"""
    extra = {k: v for k, v in kw.items() if k in M.KWARGS}
    eff = level if thinking else M.OFF_TOOLS_LEVEL if tl else M.EFFORT_DEFAULT  # (off with tools: muse's low)
    text = tk.apply_chat_template(json.loads(json.dumps(list(msgs))), tools=tl, add_generation_prompt=True,
                                  tokenize=False, reasoning_effort=eff, **extra)
    if not thinking and not tl:  # (with tools: low's form, nothing appended)
        text += M.OFF_HEADER
    return tk(text, add_special_tokens=False)["input_ids"], text


def part_a(c, tk):
    print("A. render")
    for name, body in CHATS.items():
        rd, msgs, tl, thinking, level, kw = server_render(c, body)
        ids = c.seg.encode_spans(rd.spans)  # (no media expansion: the placeholders as rendered)
        ref, text = hf_ids(tk, msgs, tl, thinking, level, kw)
        same = ids == ref
        first = next((i for i, (a, b) in enumerate(zip(ids, ref)) if a != b), min(len(ids), len(ref)))
        plain_off = c.seg.encode_spans(server_render(c, body, plain=False)[0].spans)
        say(same and rd.text == text and plain_off == ids, f"render {name}",
            f"{len(ids)} ids · thinking {thinking} ({level})" + ("" if same else f" · differs at {first}: "
                                                                 f"{ids[first:first + 6]} vs {ref[first:first + 6]}"))
    # efforts → the template's strength line
    want = {"low": 8, "medium": 32, "high": 256, "xhigh": 512}
    got = {}
    for e in ("minimal", "low", "medium", "high", "xhigh", "max", None, "none"):
        body = dict(KW, messages=[{"role": "user", "content": "x"}], **({"reasoning_effort": e} if e else {}))
        rd = server_render(c, body)[0]
        got[e] = int(re.search(r"Reasoning strength: (\d+)\.", rd.text).group(1))
    exp = {"minimal": 8, "low": 8, "medium": 32, "high": 256, "xhigh": 512, "max": 512, None: 512, "none": 512}
    say(got == exp and set(want) == set(M.TEMPLATE_EFFORTS), "efforts", f"{got}")
    rd = server_render(c, CHATS["off none"])[0]
    ids = c.seg.encode_spans(rd.spans)
    rt = server_render(c, CHATS["off tools"])[0]
    say(rd.text.endswith("<|start|>assistant to=user<|message|>") and not rd.reasoning and not rd.no_think and
        ids[-3:] == c.encode_text(" to=user") + [c.message] and ids[-5:-3] == [c.start, c.think_open[1]] and
        rt.text.endswith("<|start|>assistant") and rt.reasoning and not rt.no_think and
        "Reasoning strength: 8." in rt.text and not server_render(c, CHATS["tools"])[0].no_think, "off form",
        f"{rd.text[-40:]!r} · with tools {rt.text[-20:]!r} (no_think {rt.no_think})")
    # ids the server relies on
    a = c.seg.added
    ok = (c.eos == {200001, 200008} and c.think_end == a["<|eom|>"] == 200007 and c.msg_start == {a["<|start|>"]}
          and c.message == 200023 and c.think_other == () and c.call is None and c.call_end is None
          and c.think_open == (200022, 140680, 328, 19669, 200023) and c.think_answer == (200022, 140680, 328, 76976,
                                                                                            200023)
          and (media.IMAGE_START, media.IMAGE_END, media.VID_START, media.VID_END, media.VID_SEP, media.IMAGE_ID,
               media.VIDEO_ID) == tuple(a[s] for s in ("<|image_start|>", "<|image_end|>", "<|vid_start|>",
                                                         "<|vid_end|>", "<|vid_frame_separator|>", "<|patch|>",
                                                         "<|video|>"))
          and c.defaults == {"temperature": 1.0, "top_k": 64, "top_p": 0.95})
    say(ok, "token ids", f"eos {sorted(c.eos)} · think_end {c.think_end} · think_open {c.think_open} · think_answer "
                         f"{c.think_answer} · media {media.IMAGE_START}…{media.VIDEO_ID} · defaults {c.defaults}")
    fmt = hr._loops_over_content(M.environment().parse(open(M.TEMPLATE, encoding="utf-8").read()))
    say(fmt and M.CONTENT_FORMAT == "openai" and chat.content_format() == "openai", "content format",
        "the template loops over content: openai")
    say(c.encode("Hello") == [200000] + c.encode_text("Hello"), "raw prompt", f"/tokenize 'Hello' {c.encode('Hello')}")


def reply_ids(c, text):
    return c.tok.encode(text, add_special_tokens=False).ids


def part_reuse(c):
    print("A2. next turn holds the first prompt + the reply")
    q = [{"role": "user", "content": "2+2?"}]
    cases = [
        ("thinking", dict(KW, messages=q),
         " to=self<|message|>Simple. x=self.y<|eom|><|start|>assistant to=user<|message|>4.<|eot|>",
         {"role": "assistant", "content": "4.", "reasoning_content": "Simple. x=self.y"}, None),
        ("off", dict(KW, messages=q, reasoning_effort="none"), "4.<|eot|>",
         {"role": "assistant", "content": "4."}, None),
        ("tool call", dict(KW, messages=q, tools=TOOLS),
         " to=self<|message|>Use the tool.<|eom|><|start|>assistant to=get_weather<|message|><atem:function_calls>\n"
         "<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Paris</atem:parameter>\n"
         "<atem:parameter name=\"days\">3</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>",
         {"role": "assistant", "content": "", "reasoning_content": "Use the tool.", "tool_calls": [CALL]},
         {"role": "tool", "tool_call_id": "call_1", "content": "Sunny"}),
    ]
    for name, body, reply, back, tool in cases:
        rd = server_render(c, body)[0]
        p1, r = c.seg.encode_spans(rd.spans), reply_ids(c, reply)
        nxt = dict(body, messages=body["messages"] + [back] + ([tool] if tool else []) +
                   [{"role": "user", "content": "And 3+3?"}])
        p2 = c.seg.encode_spans(server_render(c, nxt)[0].spans)
        hold = len(p1) + len(r)
        say(p2[:hold] == p1 + r, f"reuse {name}", f"first prompt {len(p1)} + reply {len(r)} held of {len(p2)}")


# ---- B. parser ---------------------------------------------------------------------------------------------------
# vLLM PR #75696 @ 9a768a06 vllm/tool_parsers/muse_tool_parser.py (the Glimmer profile of muse_glimmer_tool_parser.py:
# reasoning recipients ("self",), content (None, "user")) — its message split on the decoded text, the oracle;
# reasoning messages joined by "\n" as its reasoning parser's non-streaming extract_reasoning; each tool message's
# calls by muse-inference's atem parser (the official one, 12-23)
_MSG_HEADER_RE = re.compile(r"(?:<\|start\|>\s*assistant)?[^\S\n]*(?:to=(?P<rcpt>[A-Za-z0-9_.\-]+))?<\|message\|>")
_MSG_END_RE = re.compile(r"<\|eom\|>|<\|eot\|>")


def _iter_messages(text):
    pos = 0
    while pos < len(text):
        header = _MSG_HEADER_RE.search(text, pos)
        if header is None:
            return
        body_start = header.end()
        end = _MSG_END_RE.search(text, body_start)
        nxt = _MSG_HEADER_RE.search(text, body_start)
        body_end = end.start() if end is not None else len(text)
        closed = end is not None
        if nxt is not None and nxt.start() < body_end:
            body_end, closed, next_pos = nxt.start(), False, nxt.start()
        else:
            next_pos = end.end() if end is not None else len(text)
        body = text[body_start:body_end]
        st = body.find("<|start|>")
        if st != -1:
            body, closed = body[:st], False
        yield header.group("rcpt"), body, closed
        pos = next_pos


def oracle(text, names, tools=True, schemas=None):
    for eos in ("<|eot|>", "<|end_of_text|>"):  # (vLLM's output text stops before the end token)
        if text.endswith(eos):
            text = text[:-len(eos)]
    reasoning, content, calls = [], [], []
    msgs = list(_iter_messages(text))
    for rc, body, _ in msgs:
        if rc == "self":
            reasoning.append(body)
        elif rc in (None, "user", "commentary"):  # (muse-inference: commentary shown)
            content.append(body)
    if not msgs and text:
        content.append(text)
    if tools:  # each tool message's body by muse-inference's atem parser (chat_model.parse_tool_body, its port)
        for rc, body, _ in msgs:
            if rc is not None and rc not in ("self", "user", "commentary"):
                st, cs, _ = M.parse_tool_body(body, names, schemas)
                calls += [(n, json.dumps(a, ensure_ascii=False)) for n, _, a in cs if st == "ok" and n is not None]
    # muse-inference: the visible messages joined by "\n\n", a blank one skipped (each body as written here)
    return "\n".join(reasoning), "\n\n".join(b for b in content if b.strip()), calls


def run_parser(c, ids, thinking, tools, pieces=None, **kw):
    p = M.Parser(c, thinking, tools, **kw)
    ev = []
    if pieces is None:
        ev += p.feed(ids, final=True)
    else:
        i = 0
        while i < len(ids):
            n = pieces.randint(1, 7)
            ev += p.feed(ids[i:i + n], final=i + n >= len(ids))
            i += n
        if not ids:
            ev += p.feed([], final=True)
    r = "".join(v for k, v in ev if k == "reasoning")
    t = "".join(v for k, v in ev if k == "content")
    calls = [(v["function"]["name"], v["function"]["arguments"]) for k, v in ev if k == "tool"]
    deltas = [v for k, v in ev if k == "tool_delta"]
    return r, t, calls, deltas, ev


REPLIES = [  # (name, reply text, thinking, tools, expected (reasoning, content, calls) or None = the oracle's only)
    ("answer", " to=self<|message|>Let me think. x=self.y and to= stays.<|eom|><|start|>assistant to=user<|message|>"
     "The answer is 4.<|eot|>", True, TOOLS, ("Let me think. x=self.y and to= stays.", "The answer is 4.", [])),
    ("call", " to=self<|message|>Need weather.<|eom|><|start|>assistant to=get_weather<|message|>"
     "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Paris</atem:parameter>\n"
     "<atem:parameter name=\"days\">3</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>", True, TOOLS,
     ("Need weather.", "", [("get_weather", '{"city": "Paris", "days": 3}')])),
    ("parallel", " to=self<|message|>Two.<|eom|><|start|>assistant to=get_weather<|message|><atem:function_calls>\n"
     "<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Rome</atem:parameter>\n</atem:invoke>\n"
     "</atem:function_calls><|eom|><|start|>assistant to=get_weather.get_weather<|message|><atem:function_calls>\n"
     "<atem:invoke name=\"get_weather.get_weather\">\n<atem:parameter name=\"city\">Oslo</atem:parameter>\n"
     "</atem:invoke>\n</atem:function_calls><|eot|>", True, TOOLS,
     ("Two.", "", [("get_weather", '{"city": "Rome"}'), ("get_weather", '{"city": "Oslo"}')])),
    ("header in body", " to=self<|message|>Call it now to=run_shell<|message|><atem:function_calls>\n"
     "<atem:invoke name=\"run_shell\">\n</atem:invoke>\n</atem:function_calls><|eot|>", True, TOOLS,
     ("Call it now", "", [("run_shell", "{}")])),
    ("commentary", " to=self<|message|>Plan.<|eom|><|start|>assistant to=commentary<|message|>Looking it up.<|eom|>"
     "<|start|>assistant to=lookup<|message|><atem:function_calls>\n<atem:invoke name=\"lookup\">\n"
     "<atem:parameter name=\"key\">a b</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>", True, TOOLS,
     ("Plan.", "Looking it up.", [("lookup", '{"key": "a b"}')])),  # (12-21: shown, muse-inference; was dropped)
    ("commentary + answer", " to=self<|message|>P<|eom|><|start|>assistant to=commentary<|message|>One.<|eom|>"
     "<|start|>assistant to=commentary<|message|> \n<|eom|><|start|>assistant to=user<|message|>Two.<|eot|>", True,
     TOOLS, ("P", "One.\n\nTwo.", [])),
    ("typed", " to=typed<|message|><atem:function_calls>\n<atem:invoke name=\"typed\">\n"
     + "".join(f'<atem:parameter name="{k}">{v}</atem:parameter>\n' for k, v in (
         ("s", "42"), ("q", '"x"'), ("n", "42"), ("bad", "abc"), ("b", " True "), ("f", "1.50"), ("e", "1"),
         ("u", "42"), ("u2", "auto"), ("z", "null"), ("zn", "null"), ("o", '{"a": 1}'), ("r", "true"), ("m", "123"),
         ("nan", "NaN"), ("x", "7"))) + "</atem:invoke>\n</atem:function_calls><|eot|>", True, TOOLS + [TYPED],
     ("", "", [("typed", json.dumps({"s": "42", "q": '"x"', "n": 42, "bad": "abc", "b": True, "f": 1.5, "e": "1",
                                     "u": 42, "u2": "auto", "z": None, "zn": None, "o": {"a": 1}, "r": "true",
                                     "m": 123, "nan": "NaN", "x": 7}))])),
    ("values", " to=run_shell<|message|><atem:function_calls>\n<atem:invoke name=\"run_shell\">\n"
     "<atem:parameter name=\"cmd\">ls -la</atem:parameter>\n<atem:parameter name=\"all\">true</atem:parameter>\n"
     "<atem:parameter name=\"o\">{\"a\": [1, 2]}</atem:parameter>\n<atem:parameter name=\"n\">null</atem:parameter>\n"
     "<atem:parameter name=\"s\"> 7 </atem:parameter>\n<atem:parameter name=\"u\">ünï</atem:parameter>\n"
     "</atem:invoke>\n</atem:function_calls><|eot|>", True, TOOLS,
     ("", "", [("run_shell", '{"cmd": "ls -la", "all": true, "o": {"a": [1, 2]}, "n": null, "s": 7, "u": "ünï"}')])),
    ("echo in reasoning", " to=self<|message|>I could write <atem:invoke name=\"run_shell\"></atem:invoke> here."
     "<|eom|><|start|>assistant to=user<|message|>No call.<|eot|>", True, TOOLS,
     ("I could write <atem:invoke name=\"run_shell\"></atem:invoke> here.", "No call.", [])),
    ("two reasoning", " to=self<|message|>A<|eom|><|start|>assistant to=self<|message|>B<|eom|><|start|>assistant "
     "to=user<|message|>C<|eot|>", True, TOOLS, ("A\nB", "C", [])),
    ("cut call", " to=self<|message|>x<|eom|><|start|>assistant to=get_weather<|message|><atem:function_calls>\n"
     "<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Par", True, TOOLS, ("x", "", [])),
    ("cut reasoning", " to=self<|message|>Still thinking to", True, TOOLS, ("Still thinking to", "", [])),
    ("off", "Hello there.<|eot|>", False, None, ("", "Hello there.", [])),
    ("off call", "Sure.<|eom|><|start|>assistant to=run_shell<|message|><atem:function_calls>\n"
     "<atem:invoke name=\"run_shell\">\n</atem:invoke>\n</atem:function_calls><|eot|>", False, TOOLS,
     ("", "Sure.", [("run_shell", "{}")])),
    ("unframed", "Hi, plain text without a header.<|eot|>", True, TOOLS, ("", "Hi, plain text without a header.", [])),
    ("bare message", "<|message|>Bare body.<|eot|>", True, TOOLS, ("", "Bare body.", [])),
]


def part_b(c):
    print("B. parser")
    rng = random.Random(7)
    for name, text, thinking, tools, exp in REPLIES:
        names = {t["function"]["name"] for t in tools or ()}
        schemas = {t["function"]["name"]: M.ToolArgs(t["function"].get("parameters") or {}) for t in tools or ()}
        ids = reply_ids(c, text)
        whole = run_parser(c, ids, thinking, tools)
        same = all(run_parser(c, ids, thinking, tools, random.Random(rng.random()))[:3] == whole[:3] for _ in range(20))
        o = oracle(text if not thinking else text, names, tools is not None, schemas)
        if not thinking:  # the off form: the prompt's answer header precedes the reply
            o = oracle(M.OFF_HEADER + text, names, tools is not None, schemas)
        leak = any(s in v for k, v in whole[4] if k in ("reasoning", "content")
                   for s in ("<|", "to=user", "to=self", "to=get", "to=run", "to=look", "to=comm", "to=typ"))
        if name in ("answer", "cut reasoning"):  # (the reasoning itself says "to=")
            leak = any("<|" in v for k, v in whole[4] if k in ("reasoning", "content"))
        ok = whole[:3] == o and (exp is None or whole[:3] == exp) and same and not leak
        say(ok, f"parse {name}", f"{len(ids)} ids · reasoning {whole[0][:30]!r} · content {whole[1][:30]!r} · "
                                 f"calls {whole[2]}" + ("" if whole[:3] == o else f" · oracle {o}") +
                                 ("" if exp is None or whole[:3] == exp else f" · want {exp}") +
                                 ("" if same else " · pieces differ") + (" · framing leaked" if leak else ""))
    # tool_choice none, one call, no tools offered
    ids = reply_ids(c, REPLIES[2][1])
    r = run_parser(c, ids, True, TOOLS, suppress=True)
    say(r[2] == [], "suppress", "tool_choice none: no calls")
    r = run_parser(c, ids, True, TOOLS, max_calls=1)
    say(r[2] == [("get_weather", '{"city": "Rome"}')] and len(r[3]) == 1, "max_calls 1", f"{r[2]}")
    r = run_parser(c, reply_ids(c, REPLIES[1][1]), True, None)
    say(r[2] == [] and r[1].startswith("<atem:function_calls>") and r[0] == "Need weather.", "no tools offered",
        f"tool body as content: {r[1][:40]!r}")


# ---- E. live tool-call streaming ----------------------------------------------------------------------------------
def part_e(c):
    """E. live tool-call streaming (stream= on, Mia's 0048, proto/stream.LiveCalls; common server/toolcheck.py): every
    part B reply and the ones below, streamed id by id and three ids at a time — the same parse as not streamed, each
    call's pieces joined = its arguments byte for byte, no text between a call's header and its last piece"""
    print("E. live tool-call streaming")
    import toolcheck
    W = {"type": "function", "function": {"name": "write_file", "parameters": {"type": "object", "properties": {
        "path": {"type": "string"}, "content": {"type": "string"}, "mode": {"type": "integer"}}}}}
    big = "".join(f'line {i}: "q" \\ <b>{chr(0x4e00 + i % 50)}</b> </atem:parameter> x \t\n' for i in range(600))

    def call(name, ps):
        return (f" to={name}<|message|><atem:function_calls>\n<atem:invoke name=\"{name}\">\n"
                + "".join(f'<atem:parameter name="{k}">{v}</atem:parameter>\n' for k, v in ps)
                + "</atem:invoke>\n</atem:function_calls>")
    extra = [
        (f"long write ({len(big)} characters, closers inside)", " to=self<|message|>Write it.<|eom|><|start|>assistant"
         + call("write_file", [("path", "a/b.md"), ("content", big), ("mode", "644")]) + "<|eot|>", 1, None),
        ("value ends in a closer-like tail", call("write_file", [("path", "a</atem:parameter>"),
                                                                 ("content", "x </atem:parameter>\n")]) + "<|eot|>",
         1, None),
        ("a parameter twice: no calls", call("write_file", [("path", "a"), ("path", "b")]) + "<|eot|>", 1, None),
        ("a call then a cut one: no calls", call("write_file", [("path", "a")]) + "<|eom|><|start|>assistant"
         + call("write_file", [("path", "b")])[:-40], 2, "length"),
        ("a name not offered", call("nope", [("x", "1")]) + "<|eot|>", 0, None),
    ]
    runs = [(n, t, th, tl, None, None) for n, t, th, tl, _ in REPLIES] + [
        (n, t, True, TOOLS + [W], live, fin) for n, t, live, fin in extra]
    for name, text, thinking, tools, live, fin in runs:
        ids = reply_ids(c, text)
        for step in (1, 3):
            bad, st = toolcheck.stream_check(M.Parser, c, ids, thinking, tools, step, fin or "stop")
            ok = not bad and (live is None or st["live"] == live)
            say(ok, f"stream {name} (step {step})", f"{st}" + ("" if ok else f" · {bad[:2]}"))
        if name.startswith("long"):
            say(st["pieces"] > 100, "stream long write: live pieces", f"{st['pieces']}")
    ids = reply_ids(c, REPLIES[2][1])
    bad, st = toolcheck.stream_check(M.Parser, c, ids, True, TOOLS, max_calls=1)
    say(not bad and st["live"] == 0, "stream one call (parallel_tool_calls false): whole", f"{st}")


def part_r(c):
    """R. response_format's grammar on the real vocabulary (common toolcheck.rf_check, xgrammar): the answer's body —
    with thinking from the <|message|> of the answer's header (Chat.json_after; the reasoning free) — the schema's JSON
    and the end token taken, other text refused"""
    print("R. response_format's grammar")
    import toolcheck
    cases = [("the JSON", reply_ids(c, '{"a": 5}<|eot|>'), True),
             ("JSON without the required key", reply_ids(c, '{"b": 5}<|eot|>'), False),
             ("text", reply_ids(c, "Hello<|eot|>"), False)]
    say(c.json_after == (c.message, True), "response_format: the answer opens at <|message|>, outside the thinking")
    for name, ok in toolcheck.rf_check(c, len(c.grammar_vocab()[0]), cases):
        say(ok, f"response_format: {name}")


# ---- C. tool_choice forcing + the scheduler's header mode, through the HTTP front ----------------------------------
ARGS = {"get_weather": {"city": "Paris", "days": 3}, "run_shell": {"cmd": "ls -la"}, "lookup": {"key": "k1"}}
REASONING = ("The user asks about the weather in Paris for the next few days. I should look at what tools I have, "
             "pick the right one, and pass the city and the number of days. Paris is the city; three days is the span. "
             "After the tool answers I can summarise the forecast in a short reply for the user.")
ANSWER_TEXT = "It will be mild and partly cloudy in Paris."


def atem(name, args):
    """a call message's body as the template's render_atem writes it"""
    ps = "".join(f'<atem:parameter name="{M.esc_attr(k)}">{v if isinstance(v, str) else json.dumps(v)}'
                 f"</atem:parameter>\n" for k, v in args.items())
    return f'<atem:function_calls>\n<atem:invoke name="{M.esc_attr(name)}">\n{ps}</atem:invoke>\n</atem:function_calls>'


def part_c_forms(c):
    """the forced openings = the template's call messages (a token prefix of one as rendered), required's openings,
    the switch"""
    for t in TOOLS:
        n = t["function"]["name"]
        call = {"id": "c1", "type": "function", "function": {"name": n, "arguments": json.dumps(ARGS[n])}}
        body = dict(KW, tools=TOOLS, messages=[{"role": "user", "content": "Go."},
                                               {"role": "assistant", "content": "", "tool_calls": [call]},
                                               {"role": "tool", "tool_call_id": "c1", "content": "ok"},
                                               {"role": "user", "content": "Again."}])
        ids = c.seg.encode_spans(server_render(c, body)[0].spans)
        f = c.force_ids(n)
        at = [i for i in range(len(ids) - len(f) + 1) if ids[i:i + len(f)] == f]
        whole = f"<|start|>assistant to={n}<|message|>" + atem(n, ARGS[n])
        head = f'<|start|>assistant to={n}<|message|><atem:function_calls>\n<atem:invoke name="'
        txt = c.decode(f, False)
        say(len(at) == 1 and whole.startswith(txt) and txt.startswith(head) and len(txt) > len(head) and
            n.startswith(txt[len(head):]), f"force {n}", f"{len(f)} ids, once in the rendered call (at {at}) · "
                                                         f"{txt[-36:]!r}")
    names = [t["function"]["name"] for t in TOOLS]
    req = c.force_ids(tools=TOOLS)
    say(req == [c.force_ids(n) for n in names] and c.force_ids(tools=TOOLS[:1]) == c.force_ids(names[0]),
        "force required", f"{len(req)} openings (one a tool), one tool offered = named")
    M.FORCE_TOOL_CHOICE = False
    try:
        say(c.force_ids("lookup") == [] and c.force_ids(tools=TOOLS) == [], "force off", "FORCE_TOOL_CHOICE False: []")
    finally:
        M.FORCE_TOOL_CHOICE = True


def part_c(c):
    """the server's whole path without a GPU: server/app.py (fastapi stand-ins), the common scheduler in header mode
    with this Chat's hooks, the fake engine whose model plans a reply (its messages' recipients, each body by the
    header it ends up under — so it follows a forced or replaced header as the model would), this Parser"""
    print("C. forcing + header mode (app → scheduler → fake engine → parser)")
    part_c_forms(c)
    import asyncio
    import importlib
    import threading
    import types
    tree = os.path.join(os.path.dirname(os.path.dirname(ROOT)), "common")
    for d in (os.path.join(tree, "tools"), os.path.join(tree, "engine", "tests"), os.path.join(ROOT, "tools"), HERE):
        if os.path.isdir(d) and d not in sys.path:
            sys.path.append(d)
    import qlog
    qlog._out = lambda *a, **kw: None
    try:
        import names  # noqa: F401  (an export: its plus.toml)
    except (OSError, SystemExit):
        nm = types.ModuleType("names")
        nm.SHORT = nm.STEM = nm.PROJECT = "mg15"
        nm.METRIC, nm.ENV = "mg15_", "MG15"
        nm.env = lambda k: f"MG15_{k}"
        sys.modules["names"] = nm
    import iface
    from fake_engine import FakeEngine
    from kvguard import KvGuard
    from scheduler import Scheduler

    class FastAPI:
        def __init__(self):
            self.routes = {}

        def post(self, path):
            return lambda fn: self.routes.setdefault(path, fn)
        get = post

    class Resp:
        def __init__(self, body=None, status_code=200, media_type=None, headers=None):
            self.body, self.status_code = body, status_code

    fa, far = types.ModuleType("fastapi"), types.ModuleType("fastapi.responses")
    fa.FastAPI, fa.Request = FastAPI, object
    far.JSONResponse = far.PlainTextResponse = far.StreamingResponse = Resp
    sys.modules.update({"fastapi": fa, "fastapi.responses": far})
    A = importlib.import_module("app")
    A.open = lambda *a, **kw: __import__("io").StringIO()

    S0, AS, TO, MSG, EOM, EOT = c.start, c.think_open[1], c.think_open[2], c.message, c.eom, c.eot
    HEAD = {rc: c.encode_text("assistant to=" + rc)[1:] for rc in ("self", "user", *ARGS)}  # [" to", recipient…]
    BODY = {n: c.encode_text(atem(n, a)) for n, a in ARGS.items()}
    BODY["self"], BODY["user"] = c.encode_text(REASONING), c.encode_text(ANSWER_TEXT)
    PLANS = {"think": ["self", "user"], "answer": ["user"], "lookup": ["self", "lookup"],
             "two": ["self", "run_shell", "lookup"], "callthink": ["lookup", "self", "user"]}
    KEYS = {tuple(c.encode_text(f"Question {k}.")[-3:]): v for k, v in PLANS.items()}

    class Glim(FakeEngine):
        def _next(self, s, extra, temp, seed):
            T = s.toks + list(extra)
            j = next((i for i in range(len(T) - 3, 2, -1) if T[i:i + 3] == [EOT, S0, AS]), None)
            msgs = KEYS.get(tuple(T[j - 3:j])) if j is not None else None
            if msgs is None:
                return super()._next(s, extra, temp, seed)
            R = T[j + 3:]
            hm = [i for i, x in enumerate(R) if x == MSG]
            eom = max((i for i, x in enumerate(R) if x == EOM), default=-1)
            if not hm or eom > hm[-1]:  # a header
                i, cur = len(hm), R[eom + 1:]
                if i >= len(msgs):
                    return EOT
                h = ([] if i == 0 else [S0, AS]) + HEAD[msgs[i]] + [MSG]
                return h[len(cur)] if cur == h[:len(cur)] and len(cur) < len(h) else MSG
            i, at = len(hm) - 1, hm[-1]
            to = max((k for k in range(at) if R[k] == TO), default=at)
            rc = c.decode(R[to + 1:at], False).lstrip("=")
            body, b = BODY.get(rc, []), R[at + 1:]
            if b == body[:len(b)] and len(b) < len(body):
                return body[len(b)]
            return EOT if rc == "user" or i >= len(msgs) - 1 else EOM

    slots, ctx, chunk, block = 2, 8192, 256, 4
    eng = Glim("rank0")
    logit = slots * (block + 1)
    eng.init(iface.cfg("/models/fake", "/work/table.tsv", 0, 2, "10.0.0.1", 29000, slots, ctx, max(chunk, logit),
                       logit, True, {"kind": "fake", "n": block}))
    eng.draft_init("fake", {})
    eng.kv_pool_init(1.0, 1.0, True)
    kv = KvGuard(eng, ctx, 512, 4.0, 2, wait_s=30.0)
    sched = Scheduler(eng, sorted(c.eos), slots, ctx, chunk, think_end=c.think_end, loop_guard=True, block=block,
                      kv=kv, msg_start=tuple(c.msg_start), think_open=c.think_open, think_other=c.think_other,
                      think_answer=c.think_answer)
    th = threading.Thread(target=sched.run, daemon=True)
    th.start()
    app = A.build(c, sched, "meta-models/Muse-Glimmer-1.5", ctx)

    class Req:
        def __init__(self, b):
            self.b = json.dumps(b).encode()

        async def body(self):
            return self.b

        async def is_disconnected(self):
            return False

    async def ask(plan, stream=False, **kw):
        b = dict(KW, messages=[{"role": "user", "content": f"Question {plan}."}], max_tokens=400, temperature=0,
                 seed=1, stream=stream, **kw)
        resp = await app.routes["/v1/chat/completions"](Req(b))
        if not stream:
            if not isinstance(resp, dict):
                return {"error": resp.status_code, "body": resp.body}
            m, ch = resp["choices"][0]["message"], resp["choices"][0]
            calls = [(t["function"]["name"], t["function"]["arguments"]) for t in m.get("tool_calls") or []]
            return {"reasoning": m.get("reasoning_content"), "content": m.get("content"), "calls": calls,
                    "finish": ch["finish_reason"], "out": resp["usage"]["completion_tokens"]}
        r, t, calls, fin = "", "", {}, None
        async for line in resp.body:
            if line.startswith("data: {"):
                for ch in json.loads(line[6:]).get("choices", []):
                    d = ch["delta"]
                    r += d.get("reasoning_content") or ""
                    t += d.get("content") or ""
                    for tc in d.get("tool_calls") or []:
                        x = calls.setdefault(tc["index"], ["", ""])
                        x[0] += tc["function"].get("name") or ""
                        x[1] += tc["function"].get("arguments") or ""
                    fin = ch.get("finish_reason") or fin
        return {"reasoning": r or None, "content": t, "calls": [tuple(v) for _, v in sorted(calls.items())],
                "finish": fin}

    W = [{"type": "function", "function": {"name": "get_weather"}}]
    named = lambda n: {"type": "function", "function": {"name": n}}  # noqa: E731
    call = lambda n: (n, json.dumps(ARGS[n], ensure_ascii=False))  # noqa: E731
    R63 = c.decode(BODY["self"][:63])
    off = {"reasoning_effort": "none"}
    cases = [  # (name, plan, request fields, stream, want: {field: value})
        ("budget 0", "think", {"thinking_token_budget": 0}, False, {"reasoning": None, "content": ANSWER_TEXT}),
        ("budget 1", "think", {"thinking_token_budget": 1}, False, {"reasoning": None, "content": ANSWER_TEXT}),
        ("budget 64", "think", {"thinking_token_budget": 64}, False, {"reasoning": R63, "content": ANSWER_TEXT}),
        ("no budget", "think", {}, False, {"reasoning": REASONING, "content": ANSWER_TEXT, "finish": "stop"}),
        ("named, thinking on", "think", {"tools": TOOLS, "tool_choice": named("get_weather")}, False,
         {"reasoning": REASONING, "content": "", "calls": [call("get_weather")], "finish": "stop"}),
        ("named, thinking off", "answer", dict(off, tools=TOOLS, tool_choice=named("lookup")), False,
         {"reasoning": None, "content": "", "calls": [call("lookup")], "finish": "stop"}),
        ("required, thinking on (its pick)", "lookup", {"tools": TOOLS, "tool_choice": "required"}, False,
         {"reasoning": REASONING, "content": "", "calls": [call("lookup")], "finish": "tool_calls"}),
        ("required, thinking off (an answer → the first tool)", "answer",
         dict(off, tools=TOOLS, tool_choice="required"), False,
         {"reasoning": None, "content": "", "calls": [call("get_weather")], "finish": "tool_calls"}),
        # (its reasoning header → the call's, then the planned answer: required lets the reply go on)
        ("required, one tool, budget 0", "think", {"tools": W, "tool_choice": "required", "thinking_token_budget": 0},
         False, {"reasoning": None, "content": ANSWER_TEXT, "calls": [call("get_weather")], "finish": "tool_calls"}),
        ("required, parallel false", "two", {"tools": TOOLS, "tool_choice": "required", "parallel_tool_calls": False},
         False, {"calls": [call("run_shell")], "finish": "tool_calls"}),
        ("auto, parallel false", "two", {"tools": TOOLS, "parallel_tool_calls": False}, False,
         {"calls": [call("run_shell")], "finish": "tool_calls"}),
        ("auto", "two", {"tools": TOOLS}, False,
         {"calls": [call("run_shell"), call("lookup")], "finish": "tool_calls"}),
        # (thinking off with tools: the official low form — the reply's reasoning stays as at low)
        ("auto, thinking off (low form: a call, then reasoning)", "callthink", dict(off, tools=TOOLS),
         False, {"reasoning": REASONING, "content": ANSWER_TEXT, "calls": [call("lookup")], "finish": "tool_calls"}),
        ("auto, thinking off (low form: reasoning kept)", "think", dict(off, tools=TOOLS), False,
         {"reasoning": REASONING, "content": ANSWER_TEXT, "calls": [], "finish": "stop"}),
        ("named, thinking on, streamed", "think", {"tools": TOOLS, "tool_choice": named("get_weather")}, True,
         {"reasoning": REASONING, "calls": [call("get_weather")], "finish": "stop"}),
        ("required, thinking off, streamed", "answer", dict(off, tools=TOOLS, tool_choice="required"), True,
         {"reasoning": None, "content": "", "calls": [call("get_weather")], "finish": "tool_calls"}),
        # tool_choice none (Chat.none_drops_tools, muse-inference): no tools offered — a tool body the reply writes is
        # text; thinking off: the tool-less off form (the reply starts in the answer's body)
        ("none, thinking on (a tool body is text)", "lookup", {"tools": TOOLS, "tool_choice": "none"}, False,
         {"reasoning": REASONING, "content": atem("lookup", ARGS["lookup"]), "calls": [], "finish": "stop"}),
        ("none, thinking off", "answer", dict(off, tools=TOOLS, tool_choice="none"), False,
         {"reasoning": None, "content": ANSWER_TEXT, "calls": [], "finish": "stop"}),
    ]

    async def tokenize(**kw):
        return (await app.routes["/tokenize"](Req(dict(KW, messages=[{"role": "user", "content": "Go."}], **kw))))[
            "tokens"]

    async def main():
        tk.update({k: await tokenize(**kw) for k, kw in (
            ("plain", {}), ("none", {"tools": TOOLS, "tool_choice": "none"}), ("auto", {"tools": TOOLS}),
            ("off plain", off), ("off none", dict(off, tools=TOOLS, tool_choice="none")),
            ("off auto", dict(off, tools=TOOLS)))})
        out = [await ask(plan, stream, **kw) for _, plan, kw, stream, _ in cases]
        M.FORCE_TOOL_CHOICE = False  # the switch off: required decoded natively (the model's own answer)
        try:
            out.append(await ask("answer", **dict(off, tools=TOOLS, tool_choice="required")))
        finally:
            M.FORCE_TOOL_CHOICE = True
        return out
    tk = {}
    try:
        res = asyncio.run(main())
    finally:
        sched.drain(__import__("time").time() + 5.0)
        th.join(10.0)
    cases.append(("FORCE_TOOL_CHOICE False: required decoded natively", "answer", {}, False,
                  {"reasoning": None, "content": ANSWER_TEXT, "calls": [], "finish": "stop"}))
    for (name, _, _, _, want), got in zip(cases, res):
        bad = {k: got.get(k) for k, v in want.items() if got.get(k) != v}
        say(not bad and not eng.contract, f"http {name}",
            " · ".join(f"{k} {str(v)[:48]!r}" for k, v in got.items() if k != "reasoning") +
            ("" if not bad else f" · want {want}"))
    ou = c.encode_text(" to=user") + [c.message]
    say(tk["none"] == tk["plain"] != tk["auto"] and tk["off none"] == tk["off plain"] != tk["off auto"] and
        tk["off none"][-3:] == ou and tk["off auto"][-3:] != ou, "tool_choice none renders no tools",
        f"/tokenize: none {len(tk['none'])} ids = no tools {len(tk['plain'])} (auto {len(tk['auto'])}); thinking off: "
        f"the tool-less off form ({len(tk['off none'])} ids, ends with ' to=user<|message|>')")
    one, aut = res[9], res[10]
    say(one["out"] < aut["out"], "one call stops", f"required + parallel false ended at the call's <|eom|>: "
                                                   f"{one['out']} tokens · auto + parallel false (the parser's one "
                                                   f"call): {aut['out']}")


# ---- D. the date's time zone, the picture resize -----------------------------------------------------------------
def part_d(c):
    print("D. date by the node's local time · picture resize")
    import time
    import tomllib
    from datetime import datetime, timedelta, timezone
    with open(os.path.join(ROOT, "serve.model.toml"), "rb") as f:
        on = tomllib.load(f).get("server", {}).get("host_tz")
    base = os.path.join(os.path.dirname(os.path.dirname(ROOT)), "common", "serve.toml")  # (tree layout)
    if os.path.exists(base):
        with open(base, "rb") as f:
            on = on is True and tomllib.load(f)["server"]["host_tz"] is False
    import settings
    pz = {z: settings.posix_tz(z) for z in ("KST+0900", "UTC+0000", "EST-0500", "+0530+0530")}
    old = os.environ.get("TZ")
    os.environ["TZ"] = pz["KST+0900"]
    time.tzset()
    try:  # the template's strftime_now under the container's TZ (as control.py sets it): the KST date
        rd = c.render(chat.normalize_messages([{"role": "user", "content": "Hi"}]), None, True, M.EFFORT_DEFAULT, {})
        want = datetime.now(timezone(timedelta(hours=9))).strftime("%Y-%m-%d")
    finally:
        if old is None:
            os.environ.pop("TZ", None)
        else:
            os.environ["TZ"] = old
        time.tzset()
    say(on and pz == {"KST+0900": "KST-9", "UTC+0000": "UTC0", "EST-0500": "EST5", "+0530+0530": "<+0530>-5:30"} and
        f"Current date: {want}." in rd.text, "host time zone",
        f"server.host_tz on (common default off) · {pz} · TZ KST-9 → 'Current date: {want}.'")
    import numpy as np
    from PIL import Image
    img = np.random.default_rng(3).integers(0, 256, (333, 517, 3), dtype=np.uint8)
    got, grid = media.image_patches(img)
    h, w = media.image_size(333, 517)
    ref = np.asarray(Image.fromarray(img, "RGB").resize((w, h), Image.Resampling.LANCZOS))
    say(np.array_equal(got, media.patchify(np.repeat(ref[None], 2, 0))), "picture resize LANCZOS",
        f"333×517 → {h}×{w}, uint8 PIL LANCZOS (muse-inference / processor resample 1), grid {grid}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--part", choices=("E", "R", "A-D"), help="E or R alone (no transformers needed), or A–D")
    a = ap.parse_args()
    c = M.Chat(a.model, True)
    if a.part in (None, "A-D"):
        from transformers import AutoTokenizer
        tk = AutoTokenizer.from_pretrained(a.model)
        part_a(c, tk)
        part_reuse(c)
        part_b(c)
        part_c(c)
        part_d(c)
    if a.part in (None, "E"):
        part_e(c)
    if a.part in (None, "R"):
        part_r(c)
    n = len(checks)
    print(f"{sum(checks)}/{n} passed")
    return 0 if all(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
