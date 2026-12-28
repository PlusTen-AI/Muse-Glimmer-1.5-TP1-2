# SPDX-License-Identifier: Apache-2.0
# Portions: Copyright contributors to the vLLM project (Apache-2.0) — the reply's message split follows Meta's vLLM PR
# #75696 @ 9a768a06 (vllm/tool_parsers/muse_tool_parser.py with its Glimmer profile muse_glimmer_tool_parser.py,
# vllm/reasoning/muse_reasoning_parser.py with _glimmer_compat) and, for the parts that file leaves to the stream,
# Meta's SGLang PR #59492 @ 871b8b40 (python/sglang/srt/parser/reasoning_parser.py MuseGlimmerDetector,
# function_call/muse_glimmer_{detector,format}.py). Portions: Copyright (c) Meta Platforms, Inc. and affiliates
# (BSD-style) — the tool-call parser (_Syntax, _Fences, _blocks, parse_tool_body), ToolArgs and the visible-message
# join follow muse-inference (pytorch/executorch @ 3c0b0e2a examples/models/muse-glimmer serving/tool_parsers/atem.py,
# schema.py, serving/framing.py, serving/serve.py); see NOTICE.
"""The model's part of the chat side (server/chat.py is the common frame, docs/iface.md §2): Muse Glimmer 1.5's
protocol — the checkpoint's chat_template.jinja (server/proto/, unchanged) rendered as Hugging Face renders it, a reply
of recipient-addressed messages, the official parsers' channel rules on its token ids.

Template (Jinja, the common proto/render.py marking): this file's Chat loads it in transformers' environment plus its
`{% generation %}` tag (AssistantTracker: renders its body) and passes the tokenizer's bos_token / eos_token /
pad_token as Hugging Face does (the template starts with bos_token). vLLM's content format for it is "openai" (the
template loops over a message's content in render_content; the common detector cannot parse the generation tag, so
CONTENT_FORMAT names it). The template tests one client key by name (`'additionalProperties' not in parameters`):
TEMPLATE_KEYS leaves it unmarked. "developer" is a role the template knows (first message: the instructions as a
system one; later: its own <|start|>developer turn), so it is kept (normalize_messages below: the common one minus its
developer → system merge, vLLM's rule for templates that do not name the role). Image parts render as <|patch|>, video
parts as <|video|>; server/media.py expands them.

A reply: the generation prompt is the bare `<|start|>assistant`; the model writes a message header ` to=<recipient>`
up to <|message|>, the body, then <|eom|> (the turn goes on: `<|start|>assistant to=…` again) or <|eot|> (the turn's
end; generation_config eos 200001 / 200008 — <|eom|> is not an end). Recipients: self = private reasoning, user = the
answer, commentary = an update between calls, any other = a tool (its body one <atem:function_calls> block).

Efforts (the template's reasoning_effort low / medium / high / xhigh → "Reasoning strength: 8 / 32 / 256 / 512" in the
system message, default xhigh; the card: "low, medium, high, or xhigh. The default is xhigh"): the common mapping —
minimal → low; low, medium, high, xhigh as named; max → xhigh (the top); none named → xhigh. The template has no off:
none / no_think / enable_thinking false → the server's off (Nano's precedent): the default effort's prompt
(xhigh's system message: off and on share the prompt up to its end) with the generation prompt followed by
` to=user<|message|>` — the form the template writes for an assistant turn without reasoning — so the reply starts in
the answer's body. A next turn renders that reply the same way: nothing to give back (Rendered.tail 0). With tools
offered, off renders the official lowest level instead: low's prompt ("Reasoning strength:
8.") ending at the bare generation prompt, nothing forced — muse rejects off (muse-inference _glimmer_chat.py:19-36,
serving/serve.py:430-436) and its lowest is low; the model opens every reply with ` to=self` (glfix glnode.md: ` to=user`
−10, a tool −15), so budget 0 there turned calls into words. Rendered.no_think stays for the hook (unused here).

Thinking budget / loop guard (the common scheduler's header mode: Chat.think_open the reasoning message's whole header
`<|start|>assistant to=self<|message|>` as token ids, think_end <|eom|>): only a reasoning body counts — the reply's
first header (` to=self<|message|>` after the generation prompt) and the later ones are followed token by token, a
header that leaves ` to=self` (answer, commentary, a tool) or one written inside an unclosed body ends the thinking; the
budget's or loop guard's <|eom|> comes inside the body (budget 1: ` to=self<|message|><|eom|>`, an empty reasoning
message); once the server closed the thinking or the budget is spent (budget 0: at once) a reasoning header the model
writes becomes the answer's (think_answer: "=self" → "=user", then <|message|> forced) — header positions only, so
`to=self` in body text stays text.

tool_choice required / named (FORCE_TOOL_CHOICE: forced as the other engines force it; False = the
official servers' native decode — vLLM supports_required_and_named False, SGLang parses_required_natively): the call's
opening is a whole message as the template writes a call — `<|start|>assistant to=NAME<|message|><atem:function_calls>
\\n<atem:invoke name="NAME` (the name's last piece left to the model when it would merge with `">`) — forced where the
reply's header leaves ` to=self` (or after the reasoning's <|eom|>; thinking off: the same — with tools offered the
low form, as thinking on). The recipient is the tool's name, so required has one opening a tool
(force_ids with tools=): their common tokens are forced and the reply draws the name among them (a token no offered
name goes on with: the first tool's — the common scheduler, Req.fsel); one tool offered = named. One call (named,
parallel_tool_calls false): the forced call message's <|eom|> ends the reply (the scheduler's one_call; the parser also
keeps the first call only). No one-token stop for auto (a call message ends with <|eom|>, as the reasoning does).

Parser (on token ids: the four framing tokens are single added tokens; vLLM's and SGLang's text rules give the same
split on the decoded text): a header is the text before <|message|> (after <|start|>, or at the reply's start, or
after <|eom|>); its recipient `to=NAME` (NAME [A-Za-z0-9_.-]+, vLLM's) right before <|message|>, else none. A body ends
at <|eom|> / <|eot|> / <|end_of_text|>, at <|start|>, or at a <|message|> inside it — a header the model wrote without
closing the body (vLLM: "observed deterministically for a call with empty arguments"): the trailing
`[^\\S\\n]*to=NAME` of the body is that header (held back while it could still be one). Bodies: self → reasoning (a
later reasoning message after "\\n", as SGLang and vLLM's non-streaming join); user, none, commentary → content
(muse-inference serving/serve.py:98-107 and SGLang show commentary; vLLM's Glimmer profile and the checkpoint's
response_template drop it — COMMENTARY_CONTENT), a later visible message after CONTENT_SEP "\\n\\n" (muse-inference's
join of its visible bodies; a blank one adds nothing; each body's own text as written — MI strips it); a tool recipient
→ parsed when it ends by muse-inference's atem parser, the official server's (serving/tool_parsers/atem.py; the
message borders stay the tokens above — muse-inference reads a header only after <|eom|> / <|eot|> on its decoded text,
where it cannot tell a token from typed text; here they are token ids, rule 6): its call blocks (a
<atem:function_calls> wrapper or a bare <atem:invoke>, not in a Markdown fence, opening the body or its line); a value
runs to the first </atem:parameter> followed (after blanks) by <atem:parameter, </atem:invoke> or the body's end — tag
text inside a value is the value; each value typed by the tool's parameters schema as muse-inference types it (ToolArgs:
a string parameter's text as written; a tool without parameters: the empty schema); a name not offered goes to the
offered tool whose wire name it is (`get_weather.get_weather` → `get_weather`, framing.py wire_tool_name); the body's
text outside its blocks is a visible message (stripped). Without tools offered a tool body comes back as content text
(the common frame's rule). A reply that does not start with a header (text that cannot become ` to=NAME`) is content
(SGLang's unframed prose); a header cut off at the reply's start is content, one after <|start|> is dropped.
Where muse-inference refuses a reply (ToolOutputError: a dead request) the engines' common rule (proto/toolstd.py)
stands instead: a name still not offered → that call dropped with a warning (rule 1); a call block left open when its
message ends (max_tokens or the end token or <|eom|>) → no calls at all (those closed before it dropped too), only the
visible text before it, nothing visible after (rule 2 — at finish "length" muse-inference's own rule, atem.py
detect_and_parse: IncompleteToolOutputError → calls = []); a block muse-inference does not read (text or a tag between
parameters, atem text between invocations, a nested wrapper, a parameter twice, an invocation without a name it reads)
→ no calls at all and that tool message's text as written in content (and any later tool message's), finish "stop"
(rule 3). So the calls are held to the reply's end (not streamed, or one call: each call one delta, at the end;
streamed with tools, a tool message's first call goes out as it decodes — Mia's DeepSeek-V4.1 0048, as TensorFold
streams these atem calls, common proto/stream.LiveCalls: its header once its <atem:invoke name="…"> is whole and names
an offered tool, each parameter's key, a value the typing keeps as written — a plain string schema, no null, nothing
its text is checked against — as JSON-escaped pieces while it decodes (a </atem:parameter> waits until what follows
says whether it ends the value), any other when it closes, the closing brace when the message ends and parses, the
call itself at the reply's end; a message or reply the rules above refuse: no more pieces, a warning). Not taken from
muse-inference: its validation of the whole arguments against the schema (a refusal; jsonschema is not in the image —
the arguments are the conversion by the whole schema, its first try)."""
import json
import math
import os
import re
from dataclasses import dataclass

import jinja2
import jinja2.ext
import jinja2.nodes

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = os.path.join(HERE, "proto", "chat_template.jinja")  # the served copy (its first line names its license)

# ---- the template's markers (added tokens, each one id) ---------------------------------------------------------------
START, MESSAGE, EOM, EOT, END_OF_TEXT = "<|start|>", "<|message|>", "<|eom|>", "<|eot|>", "<|end_of_text|>"
IMAGE, VIDEO = "<|patch|>", "<|video|>"     # the template's image / video placeholders (server/media.py expands them)
OFF_HEADER = " to=user" + MESSAGE           # thinking off: after the generation prompt (the template's no-reasoning turn)
COMMENTARY_CONTENT = True                   # to=commentary bodies: content (muse-inference, SGLang; False: dropped —
#                                             vLLM's Glimmer profile, the checkpoint's response_template)
CONTENT_SEP = "\n\n"                        # between a reply's visible messages (muse-inference: "\n\n".join)
FORCE_TOOL_CHOICE = True                    # tool_choice required / named forced; False: decoded natively

# the common Jinja frame's names (proto/render.py reads them; chat.Chat is replaced by this file's Chat)
THINK = THINK_END = CALLS = CALLS_END = CALL = CALL_END = ""
GRAMMAR = ()
KNOWN_ROLES = ("system", "developer", "user", "assistant", "tool")
KWARGS = ("cutoff_date", "current_date", "deferred_render_mode")  # the template's own options a client may set
MSG_STARTS = (START,)
TEMPLATE_KEYS = ("additionalProperties",)   # proto/render.py: fn_line tests `'additionalProperties' not in p`
CONTENT_FORMAT = "openai"                   # vLLM's resolution (the template loops over a message's content)
OFF_CLOSES_THINK = False

# ---- efforts ----------------------------------------------------------------------------------------------------------
EFFORT_LEVEL = {"minimal": "low", "low": "low", "medium": "medium", "high": "high", "xhigh": "xhigh", "max": "xhigh"}
EFFORT_DEFAULT = "xhigh"   # the template's default (reasoning_effort | default('xhigh'))
OFF_TOOLS_LEVEL = "low"    # thinking off with tools offered: the official lowest level
TEMPLATE_EFFORTS = ("low", "medium", "high", "xhigh")


# (proto/render.py reads the names above from this module when it is imported: after them)
from proto import render as hr  # noqa: E402
from proto import toolstd  # noqa: E402
from proto.stream import Detok, LiveCalls, Pairs, add_call, call_id, qlog  # noqa: E402
from proto.tokens import SpanTokenizer, byte_level_vocab  # noqa: E402


class TemplateError(ValueError):
    pass


def prepare_message(m):
    """The template only compares, tests and concatenates client strings (its esc / replace / lower run inside the
    marks): nothing to do first."""
    return m


def template_vars(thinking, level):
    """the template's reasoning_effort: the level when thinking, the default when off (the server's off form shares
    the default's prompt)"""
    return {"reasoning_effort": level if thinking and level in TEMPLATE_EFFORTS else EFFORT_DEFAULT}


def tool_kwargs(body, kw):
    return kw


# ---- requests ---------------------------------------------------------------------------------------------------------
def normalize_messages(messages):
    """chat.normalize_messages without the developer → system merge (this template names the developer role): content
    as chat._text gives it (content format "openai": a list of parts; image / video parts of user messages → .media),
    reasoning_content folded into reasoning (both set), tool-call arguments as objects, tool_call_id and name kept."""
    import chat as frame  # (the common frame's helpers; imported here — it imports this module)
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty array")
    out, mp = frame.Messages(), ([] if frame.media else None)
    for i, m in enumerate(messages):
        if not isinstance(m, dict) or not isinstance(m.get("role"), str):
            raise ValueError(f"messages[{i}] must be an object with a role")
        role = m["role"]
        c = m.get("content")
        if role == "assistant" and isinstance(m.get("refusal"), str) and m["refusal"] and not c:
            c = [{"type": "refusal", "refusal": m["refusal"]}]
        if role == "tool" and isinstance(c, list):  # muse-inference serve.py:261-324 joins its text parts with nothing
            c = "".join(frame._text(i, role, [p], mp) for p in c)  # (the common frame: "\n", vLLM's)
        n = {"role": role, "content": frame._text(i, role, c, mp)}
        if role == "assistant":
            rs = m.get("reasoning") if m.get("reasoning") is not None else m.get("reasoning_content")
            if rs is not None:
                if not isinstance(rs, str):
                    raise ValueError(f"messages[{i}].reasoning must be a string")
                n["reasoning"] = n["reasoning_content"] = rs
            if m.get("tool_calls"):
                if not isinstance(m["tool_calls"], list):
                    raise ValueError(f"messages[{i}].tool_calls must be an array")
                n["tool_calls"] = frame._tool_calls(i, m["tool_calls"])
        elif role == "tool" and m.get("tool_call_id") is not None:
            n["tool_call_id"] = m["tool_call_id"]
        if isinstance(m.get("name"), str):
            n["name"] = m["name"]
        out.append(n)
    out.media = tuple(mp or ())
    return out


# ---- the template -----------------------------------------------------------------------------------------------------
class _Generation(jinja2.ext.Extension):
    """transformers' AssistantTracker as rendering sees it: {% generation %} … {% endgeneration %} is a call block whose
    output is its body's (the same scoping)."""
    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return jinja2.nodes.CallBlock(self.call_method("_support"), [], [], body).set_lineno(lineno)

    def _support(self, caller):
        return caller()


def environment():
    """proto/render.py's environment (transformers' chat-template one) with the generation tag"""
    env = hr._environment()
    env.add_extension(_Generation)
    return env


def load_template(path=TEMPLATE):
    with open(path, encoding="utf-8") as f:
        return environment().from_string(f.read())


@dataclass(frozen=True)
class Rendered:
    """spans: (client, text) pieces in order (proto/render.py); reasoning: the reply starts with its header (the
    scheduler follows it from there); media: the image / video parts in authored order; tail: the prompt's last tokens a
    next turn renders otherwise — none (the off form is the template's own); no_think: the common hook (app.py:
    budget 0, no thinking header later) — not set here since 12-23 (thinking off with tools = the official low form)."""
    spans: tuple
    reasoning: bool
    media: tuple = ()
    tail: int = 0
    no_think: bool = False

    @property
    def text(self):
        return "".join(s for _, s in self.spans)


def _special(v):
    return v.get("content") if isinstance(v, dict) else v


def esc_header(v):
    """the template's esc_header macro (a call header's tool name)"""
    s = str(v).replace("<|", "< |").replace("<image>", "< image>").replace("<video>", "< video>")
    return s.replace("\r", " ").replace("\n", " ")


def esc_attr(v):
    """the template's esc_attr macro (the invoke's name attribute)"""
    return esc_header(v).replace("&", "&amp;").replace('"', "&quot;").replace("'", "&#39;").replace("<", "&lt;") \
        .replace(">", "&gt;")


class Chat:
    media_tokens = 0  # a request's image / video tokens at most (server.max_media_tokens, set by main.py; 0 = no cap)
    # tool_choice "none": the prompt rendered without the tools, the reply parsed as one without tools (app.py; the
    # official server, muse-inference serving/serve.py:513, and SGLang) — so thinking off takes the tool-less off form
    none_drops_tools = True
    tool_std = True  # the common tool-call rule (proto/toolstd.py; grammar.py: schema aliases, never a 400)

    def __init__(self, model_dir, plain_specials=True):
        self.model_dir, self.plain, self._media = model_dir, plain_specials, None
        self.seg = SpanTokenizer(model_dir)
        self.tok = self.seg.full  # all added tokens (ids ↔ text)
        if not os.path.exists(TEMPLATE):
            raise NotImplementedError(f"the checkpoint's chat template at {TEMPLATE}")
        self.template = load_template()
        own = os.path.join(model_dir, "chat_template.jinja")
        if qlog and os.path.exists(own):  # the served template is the repo's copy; say so if the checkpoint differs
            with open(own, encoding="utf-8") as f, open(TEMPLATE, encoding="utf-8") as g:
                if f.read() != g.read().split("\n", 1)[1]:
                    qlog.warn("chat", f"{own} differs from server/proto/chat_template.jinja (serving the latter)")
        a = self.seg.added
        self.start, self.message, self.eom, self.eot = a[START], a[MESSAGE], a[EOM], a[EOT]
        self.end_of_text = a[END_OF_TEXT]
        self.markers = {self.start, self.message, self.eom, self.eot, self.end_of_text}
        self.msg_start = {a[s] for s in MSG_STARTS}  # P146: a checkpoint at the start of a prompt's last message
        # the scheduler's header mode: the reasoning message's whole header (think_open) and the answer's
        # (think_answer), parting at the recipient's token; <|eom|> closes any body
        hs, hu = self.seg.encode_text("assistant to=self"), self.seg.encode_text("assistant to=user")
        if len(hs) != 3 or len(hu) != 3 or hs[:2] != hu[:2] or \
                [self.decode([x], False) for x in (hs[1], hs[2], hu[2])] != [" to", "=self", "=user"]:
            raise ValueError(f"'assistant to=self' / 'assistant to=user' tokenize as {hs} / {hu}: not the headers the "
                             "scheduler follows")
        self.think_open = (self.start, *hs, self.message)
        self.think_answer = (self.start, *hu, self.message)
        self.think_end, self.think_other = self.eom, ()
        # response_format with thinking (common grammar.After): the answer's body opens at the <|message|> of a header
        # that left the reasoning (the scheduler's header mode: not thinking then) — the reasoning itself is free
        self.json_after = (self.message, True)
        self.call = self.call_end = None  # a call message ends with <|eom|> like the reasoning: no one-token stop
        with open(os.path.join(model_dir, "generation_config.json")) as f:
            gc = json.load(f)
        eos = gc.get("eos_token_id", [])
        self.eos = set(eos if isinstance(eos, list) else [eos])
        # server defaults = generation_config (the card's temperature 1.0, top_p 0.95, top_k 64)
        self.defaults = {"temperature": gc.get("temperature", 1.0), "top_k": gc.get("top_k", -1),
                         "top_p": gc.get("top_p", 1.0)}
        with open(os.path.join(model_dir, "tokenizer_config.json"), encoding="utf-8") as f:
            tc = json.load(f)
        # Hugging Face passes the tokenizer's special tokens to the template (apply_chat_template)
        self.special = {k: _special(tc[k]) for k in ("bos_token", "eos_token", "pad_token") if tc.get(k)}


    def grammar_vocab(self):
        """response_format / P808 (common grammar.py): xgrammar's raw vocabulary — the byte-level BPE pieces' bytes,
        every added token (the four framing tokens …) bytes no text has (proto/tokens.byte_level_vocab) — and the end
        ids"""
        if getattr(self, "_gvocab", None) is None:
            self._gvocab = byte_level_vocab(self.model_dir)
        return self._gvocab, sorted(self.eos)

    def template_vars(self, thinking, level):
        return dict(self.special, **template_vars(thinking, level))

    def template_kwargs(self, body):
        return tool_kwargs(body, dict(body.get("chat_template_kwargs") or {}))

    def render(self, messages, tools=None, thinking=True, level=EFFORT_DEFAULT, kwargs=None,
               add_generation_prompt=True):
        """→ Rendered. thinking on: the prompt ends with the generation prompt `<|start|>assistant` (the reply writes
        its header); off: + ` to=user<|message|>` (template text: the answer's header, so the reply is the answer) —
        with tools offered the official low form (low's prompt, the bare generation prompt, the reply thinks as at
        low)."""
        if not thinking and tools and add_generation_prompt:
            thinking, level = True, OFF_TOOLS_LEVEL  # (the official lowest level: the reply as at low)
        try:
            rd = hr.render(self.template, messages, tools, self.template_vars(thinking, level), kwargs,
                           add_generation_prompt, self.plain)
        except hr.TemplateError as e:
            raise TemplateError(str(e)) from e
        spans, reasoning, no_think = rd.spans, False, False
        if add_generation_prompt:
            if not spans or spans[-1][0] or not spans[-1][1].endswith(START + "assistant"):
                raise TemplateError("the template's generation prompt is not <|start|>assistant")
            if thinking:
                reasoning = True
            else:
                spans = spans[:-1] + ((False, spans[-1][1] + OFF_HEADER),)
        return Rendered(spans, reasoning, tuple(getattr(messages, "media", ())), no_think=no_think)

    def encode_chat(self, rendered):
        ids = self.seg.encode_spans(rendered.spans)
        if not rendered.media:
            return ids
        import chat as frame  # (the common frame: media, media_items, Prompt; imported here — it imports this module)
        if frame.media is None:
            raise ValueError("image / video input needs server/media.py")
        if self._media is None:
            self._media = frame.media.Media(self.model_dir)
        items = frame.media_items(self._media, list(rendered.media), self.media_tokens)
        ex, spans = self._media.expand(ids, items, self.encode_text)
        p = frame.Prompt(ex)
        p.media = frame.media.Plan(items, spans)
        return p

    def call_opening(self, name):
        """a call message's opening as the template writes it (header `<|start|>assistant to=NAME<|message|>`, then the
        body's run cut to its longest token prefix whose text stays within `<atem:function_calls>\\n<atem:invoke
        name="NAME` — DeepSeek-V4.1's cut: a name's last piece that would merge with `">` is left to the model)"""
        hdr = [self.start] + self.seg.encode_text("assistant to=" + esc_header(name)) + [self.message]
        want = f'<atem:function_calls>\n<atem:invoke name="{esc_attr(name)}'
        run, k = self.seg.encode_text(want + '">\n<'), 0
        while k < len(run) and want.startswith(self.decode(run[:k + 1], False)):
            k += 1
        return hdr + run[:k]

    def force_ids(self, named=None, tools=None):
        """tool_choice forcing (FORCE_TOOL_CHOICE; else [] — decoded natively, as the official Muse parsers do): named →
        its call's opening; required → one opening a tool offered (the common app forces their common tokens and the
        reply chooses the rest among them), the opening itself when one tool is offered"""
        if not FORCE_TOOL_CHOICE:
            return []
        if named is not None:
            return self.call_opening(named)
        names = list(dict.fromkeys(t["function"]["name"] for t in tools or ()))
        if len(names) == 1:
            return self.call_opening(names[0])
        return [self.call_opening(n) for n in names]

    def encode(self, text):
        """A raw prompt (/v1/completions, /tokenize): the tokenizer with its added tokens and its post-processor's
        <|begin_of_text|> (vLLM: add_special_tokens true for a completion)."""
        return self.tok.encode(text, add_special_tokens=True).ids

    def encode_text(self, text):
        """Plain text, never an added token."""
        return self.seg.encode_text(text)

    def decode(self, ids, skip_special_tokens=True):
        return self.tok.decode(list(ids), skip_special_tokens=skip_special_tokens)


# ---- tool calls (muse-inference serving/tool_parsers/atem.py @ 3c0b0e2a: the official server parser) ------------------
_RCPT = r"[A-Za-z0-9_.\-]+"
_HEADER_RCPT_RE = re.compile(r"to=(" + _RCPT + r")\Z")                 # a header's recipient, right before <|message|>
_BODY_HEADER_RE = re.compile(r"[^\S\n]*to=(" + _RCPT + r")\Z")         # a header written inside an unclosed body
_HOLD_TO_RE = re.compile(r"[^\S\n]*to=[A-Za-z0-9_.\-]*\Z")             # text that may still become such a header
_HOLD_WS_RE = re.compile(r"[^\S\n]+(?:to?)?\Z")                        # … or its start (" ", " t", " to")
_FUNCTION_CALLS_OPEN = "<atem:function_calls>"
_INVOKE_OPEN = "<atem:invoke"
_ATEM_TAG_RE = re.compile(r"</?atem:(?:function_calls|invoke|parameter)\b")          # atem.py:30
_ATEM_OPEN_RE = re.compile(r'<atem:(invoke|parameter)\s+name="([^"]*)"\s*>')        # atem.py:31
_PARAMETER_END_RE = re.compile(r"</atem:parameter>\s*(?=<atem:parameter|</atem:invoke>|\Z)")  # atem.py:32-34


class _Invocation:
    __slots__ = ("start", "name", "body", "end", "parameters", "malformed")

    def __init__(self, start, name, body):
        self.start, self.name, self.body, self.end, self.parameters, self.malformed = start, name, body, None, [], False


class _Syntax:
    """muse-inference atem.py:48-125 _Syntax on one tool message's body: the tags in order; a parameter's value runs from
    its opening tag to the first </atem:parameter> followed (after blanks) by <atem:parameter, </atem:invoke> or the
    body's end — tags inside it are its text (skipped); an invocation is malformed when text other than blanks stands
    between its parameters or an invocation opens inside it."""

    def __init__(self, text):
        self.invocations, self.markers, self.wrapper_ends, self.nested_wrappers = {}, [], {}, set()
        self._wrappers, self.parameters, self.text = [], [], text
        self._parameter_ends = list(_PARAMETER_END_RE.finditer(text))
        self._close_index, self._active, self._cursor = 0, None, 0
        skip = 0
        for tag in _ATEM_TAG_RE.finditer(text):
            if tag.start() < skip:
                continue
            skip = self._parameter(tag)
            if not skip:
                self._record_tag(tag)

    def _parameter(self, tag):
        active = self._active
        if tag.group() != "<atem:parameter" or active is None:
            return 0
        opening = _ATEM_OPEN_RE.match(self.text, tag.start())
        closes = self._parameter_ends
        while self._close_index < len(closes) and closes[self._close_index].start() < tag.start():
            self._close_index += 1
        if opening is None:
            return 0
        if self._close_index == len(closes):
            self.parameters.append((opening.end(), len(self.text)))
            return len(self.text)
        close = closes[self._close_index]
        active.malformed |= bool(self.text[self._cursor:tag.start()].strip())
        active.parameters.append((opening.group(2), opening.end(), close.start()))
        self.parameters.append((opening.end(), close.start()))
        self._cursor = close.end()
        return close.end()

    def _record_tag(self, tag):
        start, text = tag.start(), self.text
        if tag.group() == "<atem:invoke":
            self.markers.append(start)
            if self._active is not None:
                self._active.malformed = True
            opening = _ATEM_OPEN_RE.match(text, start)
            self._active = _Invocation(start, opening.group(2) if opening else None,
                                       opening.end() if opening else tag.end())
            self.invocations[start] = self._active
            self._cursor = self._active.body
        elif text.startswith("</atem:invoke>", start) and self._active is not None:
            self._active.malformed |= bool(text[self._cursor:start].strip())
            self._active.end = start + len("</atem:invoke>")
            self._active = None
        elif text.startswith(_FUNCTION_CALLS_OPEN, start):
            self.markers.append(start)
            if self._wrappers:
                self.nested_wrappers.add(self._wrappers[0])
            self._wrappers.append(start)
        elif text.startswith("</atem:function_calls>", start):
            if self._wrappers:
                self.wrapper_ends[self._wrappers.pop()] = start + len("</atem:function_calls>")
            self._active = None

    def block_end(self, start):
        if self.text.startswith(_INVOKE_OPEN, start):
            return self.invocations[start].end
        return self.wrapper_ends.get(start)


class _Fences:
    """muse-inference framing.py:27-74 FenceTracker: whole Markdown fence lines (a call block inside one is text)"""

    def __init__(self):
        self.marker, self.width, self.indent = None, 3, 0

    def scan(self, text, start, end):
        for pos in range(start, end):
            ch = text[pos]
            if ch == "\n":
                self.indent = 0
            elif ch in " \t" and self.indent <= 3:
                self.indent += 1 if ch == " " else 4 - self.indent % 4
            elif self.indent <= 3 and ch in "`~":
                self._line(text, pos)
                self.indent = 4
            else:
                self.indent = 4

    def _line(self, text, pos):
        end = text.find("\n", pos)
        line = text[pos:end if end >= 0 else len(text)]
        run = len(line) - len(line.lstrip(line[0]))
        suffix = re.split(r"<\|eo[mt]\|>", line[run:], maxsplit=1)[0]
        if self.marker is None:
            if run >= 3 and (line[0] == "~" or "`" not in suffix):
                self.marker, self.width = line[0], run
        elif line[0] == self.marker and run >= self.width and not suffix.strip(" \t\r"):
            self.marker = None


def _blocks(text, syntax):
    """muse-inference atem.py:128-186 _tool_blocks within one tool message: (start, end or None) of each call block — a
    <atem:function_calls> wrapper or a bare <atem:invoke> — that is not inside a Markdown fence and either opens the
    body (only blanks before it) or starts its line; a wrapper passed over owns its children"""
    visible, at = [], 0
    for begin, stop in syntax.parameters:  # framing.py _masked_text: values blanked
        visible += [text[at:begin], " " * (stop - begin)]
        at = stop
    visible = "".join(visible) + text[at:]
    offset = scanned = excluded = 0
    fences, line_text, header, header_text = _Fences(), False, True, False
    for start in syntax.markers:
        if start < max(offset, excluded):
            continue
        prefix = visible[scanned:start]
        line_text = (line_text if "\n" not in prefix else False) or bool(prefix.rsplit("\n", 1)[-1].strip())
        header_text |= bool(prefix.strip())
        fences.scan(visible, scanned, start)
        scanned = start
        if fences.marker is not None or (not (header and not header_text) and line_text):
            if text.startswith(_FUNCTION_CALLS_OPEN, start):
                excluded = syntax.block_end(start) or len(text)
            continue
        end = syntax.block_end(start)
        yield start, end
        if end is None:
            return
        offset = scanned = end
        fences, line_text, header = _Fences(), False, False


def wire_tool_name(name):
    """muse-inference framing.py:77-78: the name a tool goes by on the wire (`head` → `head.head`)"""
    return name if "." in name else f"{name}.{name}"


def parse_tool_body(text, names, schemas):
    """One tool message's body → (status, calls, text), muse-inference AtemToolCallDetector.detect_and_parse /
    _parse_calls (atem.py:216-292) on it: "ok" — calls [(name, raw name, arguments)] in order (a name not offered goes
    to the one offered name whose wire name it is, `read.read` → read, atem.py:271-276; still not offered: name None —
    the caller drops it, rule 1) and text the body outside its blocks; "incomplete" — a block not closed (text: the body
    before it); "malformed" — anything muse-inference refuses (ToolOutputError: a block without a complete invocation,
    atem text between or after invocations, text between parameters, a tag it does not read, a nested wrapper, a
    parameter twice; text: the body). schemas: offered name → ToolArgs."""
    syntax = _Syntax(text)
    invs = iter(syntax.invocations.values())
    inv = next(invs, None)
    normal, calls, offset = [], [], 0
    for start, end in _blocks(text, syntax):
        normal.append(text[offset:start])
        if end is None:
            return "incomplete", [], "".join(normal)
        offset = end
        if start in syntax.nested_wrappers:
            return "malformed", [], text
        selected = []
        while inv is not None and inv.start < end:
            if inv.start >= start:
                selected.append(inv)
            inv = next(invs, None)
        if not selected:
            return "malformed", [], text
        cursor = start
        for v in selected:
            gap = text[cursor:v.start].replace(_FUNCTION_CALLS_OPEN, "")
            if "atem:" in gap or v.end is None or v.malformed or v.name is None:
                return "malformed", [], text
            cursor = v.end
            raw = {}
            for key, b, e in v.parameters:
                if key in raw:
                    return "malformed", [], text
                raw[key] = text[b:e]
            name = v.name
            if name not in names:
                hits = [k for k in names if wire_tool_name(k) == name]
                name = hits[0] if len(hits) == 1 else None
            args = {} if name is None else {k: schemas[name].coerce(k, x) for k, x in raw.items()}
            calls.append((name, v.name, args))
        if "atem:" in text[cursor:end].replace("</atem:function_calls>", ""):
            return "malformed", [], text
    normal.append(text[offset:])
    return "ok", calls, "".join(normal)


def decode_value(raw):
    """a parameter's value without a schema (a tool offered without parameters, a name no offered tool has): JSON when
    it parses, else the raw string (vLLM _decode_value; SGLang's; the response_template's json value parser with
    allow_non_json, strip false)"""
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, ValueError, RecursionError):
        return raw


class _Spent(Exception):
    pass


class ToolArgs:
    """muse-inference's lossless ATEM scalar conversion (serving/tool_parsers/schema.py @ 3c0b0e2a ToolSchema.coerce,
    _property, _declares; the official side): a parameter's raw text typed by the tool's `parameters` JSON
    Schema — the key's schema (properties, additionalProperties, $ref to a local fragment, anyOf / oneOf / allOf), then
    null when it says "null" and declares null; the raw text unchanged when it declares string and the text is a valid
    string for it; true / false (any case, stripped) when it declares boolean; else JSON (a JSON string, NaN or
    ±Infinity → the raw text); text that is no JSON but a plain number → int / float when it declares integer /
    number; else the raw text. The string test is MI's scalar validation (type, enum, const, minLength / maxLength,
    allOf / anyOf / oneOf / not, if / then / else, $ref) without its two regex keywords (pattern, patternProperties:
    Python's re has no timeout and the parser runs on the server's event loop; MI's regex has 100 ms). Not taken: MI's
    whole-arguments validation and its retry over the schema's object alternatives, which ends in a 502 when none
    validates — here the arguments are the conversion by the whole schema (its first try) and the call is returned as
    written."""
    BUDGET = 65536  # schema visits a call (MI ToolOutputBudget); past it: the schema-less decode_value

    def __init__(self, schema):
        self.root = schema
        self.legacy = "draft-07" in str(schema.get("$schema", ""))  # draft 7: $ref replaces its siblings
        self.left = 0

    def _spend(self):
        self.left -= 1
        if self.left < 0:
            raise _Spent

    def _resolve(self, ref):
        if not isinstance(ref, str) or not ref.startswith("#"):
            return {}
        node = self.root
        for part in [p for p in ref[1:].split("/") if p]:
            part = part.replace("~1", "/").replace("~0", "~")
            if isinstance(node, dict) and part in node:
                node = node[part]
            elif isinstance(node, list) and part.isdigit() and int(part) < len(node):
                node = node[int(part)]
            else:
                return {}
        return node if isinstance(node, (dict, bool)) else {}

    def _property(self, schema, key, seen=()):
        self._spend()
        if not isinstance(schema, dict) or id(schema) in seen:
            return {}
        seen = (*seen, id(schema))
        if "$ref" in schema and self.legacy:
            return self._property(self._resolve(schema["$ref"]), key, seen)
        pieces = []
        if "$ref" in schema:
            pieces.append(self._property(self._resolve(schema["$ref"]), key, seen))
        props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
        if key in props:
            pieces.append(props[key])
        elif "additionalProperties" in schema:  # (patternProperties not read: see the class)
            pieces.append(schema["additionalProperties"])
        for kw in ("anyOf", "oneOf", "allOf"):
            if isinstance(schema.get(kw), list):
                # a property can occur in more than one oneOf branch even when whole objects match one branch (MI)
                pieces.append({"anyOf" if kw == "oneOf" else kw: [self._property(c, key, seen) for c in schema[kw]]})
        return {"allOf": pieces} if pieces else {}

    def _declares(self, schema, kind, seen=()):
        self._spend()
        if not isinstance(schema, dict) or id(schema) in seen:
            return False
        seen = (*seen, id(schema))
        if "$ref" in schema and self.legacy:
            return self._declares(self._resolve(schema["$ref"]), kind, seen)
        declared = schema.get("type", [])
        if kind == declared or isinstance(declared, list) and kind in declared:
            return True
        enum = schema.get("enum") if isinstance(schema.get("enum"), list) else []
        if kind == "string" and (isinstance(schema.get("const"), str) or any(isinstance(v, str) for v in enum)):
            return True
        if "$ref" in schema and self._declares(self._resolve(schema["$ref"]), kind, seen):
            return True
        return any(self._declares(c, kind, seen) for kw in ("anyOf", "oneOf", "allOf")
                   for c in (schema.get(kw) if isinstance(schema.get(kw), list) else ()))

    def _valid(self, schema, v, seen=()):
        """JSON Schema validation of a scalar v (a str or None) — the keywords that can reject one"""
        self._spend()
        if isinstance(schema, bool):
            return schema
        if not isinstance(schema, dict):
            return True
        if "$ref" in schema:
            if id(schema) in seen:
                return True
            ok = self._valid(self._resolve(schema["$ref"]), v, (*seen, id(schema)))
            if self.legacy or not ok:
                return ok
        t = schema.get("type")
        if t is not None:
            kind = "null" if v is None else "string"
            if not (kind == t or isinstance(t, list) and kind in t):
                return False
        if "enum" in schema and isinstance(schema["enum"], list) and \
                not any(type(x) is type(v) and x == v for x in schema["enum"]):
            return False
        if "const" in schema and not (type(schema["const"]) is type(v) and schema["const"] == v):
            return False
        if isinstance(v, str):
            n = len(v)
            if isinstance(schema.get("minLength"), int) and n < schema["minLength"]:
                return False
            if isinstance(schema.get("maxLength"), int) and n > schema["maxLength"]:
                return False
        subs = lambda kw: schema.get(kw) if isinstance(schema.get(kw), list) else None  # noqa: E731
        if subs("allOf") is not None and not all(self._valid(c, v, seen) for c in subs("allOf")):
            return False
        if subs("anyOf") is not None and not any(self._valid(c, v, seen) for c in subs("anyOf")):
            return False
        if subs("oneOf") is not None and sum(bool(self._valid(c, v, seen)) for c in subs("oneOf")) != 1:
            return False
        if "not" in schema and self._valid(schema["not"], v, seen):
            return False
        if "if" in schema:
            branch = "then" if self._valid(schema["if"], v, seen) else "else"
            if branch in schema and not self._valid(schema[branch], v, seen):
                return False
        return True

    def coerce(self, key, value):
        """MI ToolSchema.coerce (raw text → typed value); past the visit budget: decode_value"""
        self.left = self.BUDGET
        try:
            return self._coerce(self._property(self.root, key), value)
        except (_Spent, RecursionError):
            return decode_value(value)

    def _coerce(self, schema, value):
        stripped = value.strip()
        if stripped == "null" and self._declares(schema, "null") and self._valid(schema, None):
            return None
        if self._declares(schema, "string") and self._valid(schema, value):
            return value
        if self._declares(schema, "boolean") and stripped.lower() in ("true", "false"):
            return stripped.lower() == "true"
        try:
            parsed = json.loads(stripped)
        except RecursionError:
            return value  # (MI: a 502 "nested too deeply")
        except ValueError:
            numeric = self._declares(schema, "integer") or self._declares(schema, "number")
            if not numeric or not re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", stripped):
                return value
            try:
                parsed = float(stripped) if any(ch in stripped for ch in ".eE") else int(stripped)
            except ValueError:
                return value
        if isinstance(parsed, str):
            return value
        if isinstance(parsed, float) and not math.isfinite(parsed):
            return value
        return parsed


_P_CLOSE = "</atem:parameter>"
_I_CLOSE = "</atem:invoke>"
_VARIES = ("enum", "const", "minLength", "maxLength", "not", "if", "then", "else", "anyOf", "oneOf", "$ref",
           "pattern")


def _fixed_string(schema):
    """every string passes this property schema whatever its text (ToolArgs._valid's keywords that read the text
    absent, its type a string's): its value is the text as written — streamable before it closes"""
    if isinstance(schema, bool):
        return schema
    if not isinstance(schema, dict) or any(k in schema for k in _VARIES):
        return False
    t = schema.get("type")
    if t is not None and not (t == "string" or isinstance(t, list) and "string" in t):
        return False
    return all(_fixed_string(c) for c in (schema.get("allOf") if isinstance(schema.get("allOf"), list) else ()))


class _Live:
    """A tool message's first call as it decodes (the module doc; Parser feeds it the body's text as it grows): read
    in the template's form — blanks, <atem:function_calls>, blanks, <atem:invoke name="…">, parameters with only blanks
    between them, </atem:invoke>; anything else (a bare invoke, text between parameters, a parameter twice, a name not
    offered, a tag over 4096 characters) stops the pieces and the parse at the message's end decides."""
    WINDOW = 4096

    def __init__(self, live, index, names, schemas):
        self.live, self.index, self.names, self.schemas = live, index, names, schemas
        self.pairs, self.stage, self.pos, self.keys = Pairs(live, index), "lead", 0, set()
        self.name = self.key = None
        self.string, self.vat, self.scan = False, 0, 0

    def _blank(self, body):
        """the blanks from pos: → the first other character's place (len(body): none yet)"""
        i = self.pos
        while i < len(body) and body[i].isspace():
            i += 1
        return i

    def feed(self, ev, body):
        while self.stage not in ("off", "end"):
            st = self.stage
            if st == "value":
                if self._value(ev, body):
                    continue
                return
            i = self._blank(body)
            rest = body[i:i + self.WINDOW]
            if not rest:
                return
            if st in ("lead", "inv"):  # <atem:function_calls>, then <atem:invoke
                want = _FUNCTION_CALLS_OPEN if st == "lead" else _INVOKE_OPEN
                if not rest.startswith(want):
                    if not want.startswith(rest):
                        self.stage = "off"
                    return
                self.pos, self.stage = (i + len(want), "inv") if st == "lead" else (i, "name")
            elif st == "name":
                m = _ATEM_OPEN_RE.match(rest)
                if m is None or m.group(1) != "invoke":
                    if ">" in rest or len(rest) == self.WINDOW:
                        self.stage = "off"
                    return
                name = m.group(2)
                if name not in self.names:
                    hits = [k for k in self.names if wire_tool_name(k) == name]
                    name = hits[0] if len(hits) == 1 else None
                if name is None:
                    self.stage = "off"  # (a name not offered: the call is dropped, rule 1)
                    return
                self.name = name
                self.live.head(ev, self.index, name)
                self.pos, self.stage = i + m.end(), "params"
            elif st == "params":
                if rest.startswith(_I_CLOSE):
                    self.stage = "end"
                    return
                m = _ATEM_OPEN_RE.match(rest)
                if m is None:  # (a tag still being written waits; anything else is not the parse's form)
                    part = _I_CLOSE.startswith(rest) or "<atem:parameter".startswith(rest) or (
                        rest.startswith("<atem:parameter") and ">" not in rest and len(rest) < self.WINDOW)
                    if not part:
                        self.stage = "off"
                    return
                key = m.group(2)
                if m.group(1) != "parameter" or key in self.keys:
                    self.stage = "off"  # (an invoke inside one, a parameter twice: malformed)
                    return
                self.keys.add(key)
                ta = self.schemas[self.name]
                ta.left = ta.BUDGET
                try:
                    p = ta._property(ta.root, key)
                    self.string = ta._declares(p, "string") and not ta._declares(p, "null") and _fixed_string(p)
                except (_Spent, RecursionError):
                    self.string = False
                self.key = key
                self.pairs.key(ev, key, self.string)
                self.pos = self.vat = self.scan = i + m.end()
                self.stage = "value"

    def _value(self, ev, body):
        """a value up to its </atem:parameter> (the first one blanks, then <atem:parameter or </atem:invoke> follow)
        → True when it closed"""
        while True:
            k = body.find(_P_CLOSE, self.scan)
            if k < 0:
                self.scan = max(self.pos, len(body) - len(_P_CLOSE) + 1)
                end = len(body) - next((n for n in range(min(len(_P_CLOSE) - 1, len(body)), 0, -1)
                                        if body.endswith(_P_CLOSE[:n])), 0)
                break
            j = k + len(_P_CLOSE)
            while j < len(body) and body[j].isspace():
                j += 1
            after = body[j:j + 15]
            if after.startswith("<atem:parameter") or after.startswith(_I_CLOSE):
                self._close(ev, body, k)
                self.pos, self.stage = k + len(_P_CLOSE), "params"
                return True
            if not after or "<atem:parameter".startswith(after) or _I_CLOSE.startswith(after):
                end = k  # (it may still end the value: the text from it waits)
                break
            self.scan = k + 1  # (value text)
        if self.string and end > self.vat:
            self.pairs.text(ev, body[self.vat:end])
            self.vat = end
        return False

    def _close(self, ev, body, k):
        if self.string:
            self.pairs.text(ev, body[self.vat:k])
            self.pairs.close(ev)
        else:
            ta = self.schemas[self.name]
            self.pairs.value(ev, json.dumps(ta.coerce(self.key, body[self.pos:k]), ensure_ascii=False))


def could_start_header(text):
    """SGLang muse_glimmer_format.could_start_header on a header's text (no <|message|> in it: that is a token here):
    whether it can still grow into ` to=NAME`"""
    s = text.lstrip()
    if not s:
        return True
    if not (s.startswith("to=") or "to=".startswith(s[:3])):
        return False
    return re.fullmatch(r"(?:t|to|to=[A-Za-z0-9_.\-]*)", s) is not None


def held(text):
    """characters at the end of an open body that may still be a header's beginning (vLLM _safe_open_body; the
    reasoning parser's " t" / " to")"""
    m = _HOLD_TO_RE.search(text) or _HOLD_WS_RE.search(text)
    return len(text) - m.start() if m else 0


class Parser:
    """Token ids of a reply → events (kind, value): ("reasoning", text), ("content", text), ("tool_delta", chunk),
    ("tool", call). thinking: the reply starts with its header (the prompt ends with the generation prompt), else in
    the answer's body (the off form); tools: the request's tool list (None: tool bodies are content text — also for
    tool_choice "none", Chat.none_drops_tools); suppress: calls dropped (vLLM's tool_choice "none"); max_calls:
    parallel_tool_calls false / named → the first call only."""

    def __init__(self, chat, thinking, tools=None, suppress=False, max_calls=None, stream=False):
        self.c, self.tools, self.suppress = chat, (tools or None), bool(tools) and suppress
        # a streamed reply's calls as they decode (_Live): its tools offered, not suppressed, more than one call allowed
        self.live = LiveCalls(stream and self.tools is not None and not self.suppress and max_calls is None)
        self.lv = None
        self.names = {t["function"]["name"] for t in self.tools} if self.tools else set()
        # a tool without parameters takes muse-inference's empty schema {} (its values typed by the same rules)
        self.schemas = {t["function"]["name"]: ToolArgs(p if isinstance(p := t["function"].get("parameters"), dict)
                                                        else {}) for t in self.tools or ()}
        self.max_calls, self.ncall = max_calls, 0
        self.det = Detok(chat, skip=False)
        self.saw_reasoning = False
        self.saw_content, self.cwait = False, None  # content text out so far; a later content body's held lead
        self.hdr, self.lead = [], True    # header ids; lead: a header with no <|start|> (could be unframed text)
        self.kind = self.pend = None
        self.out = []  # the calls' events, held to the reply's end
        # cut: a tool message left a call block open (no calls; nothing visible after it); broken: one muse-inference
        # refuses (no calls; each tool message's text shown from there on)
        self.cut = self.broken = False
        if thinking:
            self.state = "head"
        else:
            self.state = "body"
            self._open("user")

    # -- events
    def _emit(self, ev, kind, txt):
        if txt:
            if ev and ev[-1][0] == kind:
                ev[-1] = (kind, ev[-1][1] + txt)
            else:
                ev.append((kind, txt))

    def _kind(self, rcpt):
        if rcpt == "self":
            return "reasoning"
        if rcpt in (None, "user"):
            return "content"
        if rcpt == "commentary":
            return "content" if COMMENTARY_CONTENT else "drop"
        return "tool" if self.tools is not None else "content"

    # -- bodies
    def _open(self, rcpt, ev=None):
        self.state, self.kind, self.pend = "body", self._kind(rcpt), ""
        self.tbody = ""  # a tool body's whole text (parsed when it ends)
        self.lv = _Live(self.live, self.ncall, self.names, self.schemas) if (
            self.live.on and self.kind == "tool" and not self.cut and not self.broken) else None
        self.cwait = "" if self.kind == "content" and self.saw_content else None
        if self.kind == "reasoning":
            if self.saw_reasoning and ev is not None:
                self._emit(ev, "reasoning", "\n")
            self.saw_reasoning = True

    def _deliver(self, ev, txt):
        if not txt or self.cut and self.kind != "reasoning":
            return
        if self.kind == "content":
            if self.cwait is not None:  # a later visible message: CONTENT_SEP before it, none for a blank one (MI)
                self.cwait += txt
                if not self.cwait.strip():
                    return
                txt, self.cwait = CONTENT_SEP + self.cwait, None
            self._emit(ev, "content", txt)
            self.saw_content = self.saw_content or bool(txt.strip())
        elif self.kind == "reasoning":
            self._emit(ev, self.kind, txt)
        elif self.kind == "tool":
            self.tbody += txt
            if self.lv is not None:  # (the message's first call as it decodes)
                self.lv.feed(ev, self.tbody)

    def _visible(self, ev, txt):
        """a tool body's text as a visible message (CONTENT_SEP before a later one, a blank one adds nothing)"""
        if txt.strip() and not self.cut:
            self._emit(ev, "content", (CONTENT_SEP if self.saw_content else "") + txt)
            self.saw_content = True

    def _tool_body(self, ev, body):
        """a tool message's body ended: muse-inference's parse of it (parse_tool_body) and the client-side rule —
        ok: its calls (an undeclared name dropped with a warning, rule 1), its text outside the blocks shown (stripped,
        as muse-inference strips a visible message); incomplete: no calls in the reply, the text before the open block
        shown, nothing visible after it (rule 2; muse-inference: dropped at finish length, refused otherwise);
        malformed: no calls in the reply, this body's text as written shown (rule 3: muse-inference refuses the whole
        reply, ToolOutputError), and every later tool body's text too."""
        if self.broken:
            self._visible(ev, body)
            return
        status, calls, text = parse_tool_body(body, self.names, self.schemas)
        if status == "malformed":
            if qlog:
                qlog.warn("parse", "malformed tool call (muse-inference does not read it): no calls, its text "
                                   "returned as content")
            self.live.drop("a tool message the parse refuses")
            self.broken = True
            self._visible(ev, body)
            return
        self._visible(ev, text.strip())
        if status == "incomplete":
            self.live.drop("a call block left open")
            self.cut = True
            return
        for j, (name, raw, args) in enumerate(calls):
            if not toolstd.declared(raw if name is None else name, self.names):
                continue
            if self.suppress or (self.max_calls is not None and self.ncall >= self.max_calls):
                continue
            if j == 0 and self.live.streamed(self.ncall):  # (its header and pieces went out: the rest now, the call
                # with the others at the reply's end)
                call = {"id": call_id(), "type": "function",
                        "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}
                self.live.finish(ev, self.ncall, call["function"]["arguments"])
                self.live.done(self.out, self.ncall, call)
            else:
                add_call(self.out, self.ncall, name, args)
            self.ncall += 1

    def _text(self, ev, txt):
        """body text in: held back while its end may still be a header"""
        self.pend += txt
        h = held(self.pend)
        out, self.pend = self.pend[:len(self.pend) - h], self.pend[len(self.pend) - h:]
        self._deliver(ev, out)

    def _close(self, ev):
        """the body ends (<|eom|> / <|eot|> / <|start|> / the reply's end): what was held is body text"""
        self.pend += self.det.flush()
        self._deliver(ev, self.pend)
        if self.kind == "tool" and not self.cut:
            self._tool_body(ev, self.tbody)
        self.pend, self.tbody, self.kind, self.lv = "", "", None, None

    # -- tokens
    def feed(self, ids, final=False):
        c, ev = self.c, []
        for t in ids:
            if self.state == "body":
                if t == c.message:  # a header inside an unclosed body (vLLM _iter_messages): its tail is the header
                    txt = self.pend + self.det.flush()
                    m = _BODY_HEADER_RE.search(txt)
                    self.pend = txt[:m.start()] if m else txt
                    self._close(ev)
                    self._open(m.group(1) if m else None, ev)
                elif t in (c.eom, c.eot, c.end_of_text):
                    self._close(ev)
                    self.state, self.hdr, self.lead = "head", [], True
                elif t == c.start:
                    self._close(ev)
                    self.state, self.hdr, self.lead = "head", [], False
                else:
                    self._text(ev, self.det.add([t]))
                continue
            # header: up to <|message|>
            if t == c.message:
                m = _HEADER_RCPT_RE.search(self.c.decode(self.hdr, False))
                self.hdr = []
                self._open(m.group(1) if m else None, ev)
            elif t == c.start:
                self.hdr, self.lead = [], False
            elif t in (c.eom, c.eot, c.end_of_text):
                self.hdr, self.lead = [], True
            else:
                self.hdr.append(t)
                if self.lead:  # no <|start|> before it: text that cannot become ` to=NAME` is unframed prose (SGLang)
                    txt = self.c.decode(self.hdr, False)
                    if not could_start_header(txt):
                        ids_, self.hdr = self.hdr, []
                        self._open(None, ev)
                        self._text(ev, self.det.add(ids_))
        if final:
            if self.state == "body":
                self._close(ev)
            elif self.hdr and self.lead:  # a header cut off at the reply's start: its text (SGLang finish / vLLM)
                self._emit(ev, "content", self.c.decode(self.hdr, False))
            self.state, self.hdr = "head", []
            if self.cut or self.broken:  # no calls (rule 2: the closed ones dropped too; rule 3)
                self.live.drop("the reply's calls dropped")
                if qlog and self.cut:
                    qlog.warn("parse", "tool call " + ("cut by max_tokens" if final == "length" else
                                                       "left open at its message's end") +
                              ": every call of the reply dropped")
                self.out = []
            ev += self.out
            self.out = []
        return ev
