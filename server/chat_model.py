# SPDX-License-Identifier: Apache-2.0
# Portions: Copyright contributors to the vLLM project (Apache-2.0) — the reply parser below follows Meta's vLLM PR
# #75696 @ 9a768a06 (vllm/tool_parsers/muse_tool_parser.py with its Glimmer profile muse_glimmer_tool_parser.py,
# vllm/reasoning/muse_reasoning_parser.py with _glimmer_compat) and, for the parts that file leaves to the stream,
# Meta's SGLang PR #59492 @ 871b8b40 (python/sglang/srt/parser/reasoning_parser.py MuseGlimmerDetector,
# function_call/muse_glimmer_{detector,format}.py); see NOTICE.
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
none / no_think / enable_thinking false → the server's off (boss D3, Nano's precedent): the default effort's prompt
(xhigh's system message: off and on share the prompt up to its end) with the generation prompt followed by
` to=user<|message|>` — the form the template writes for an assistant turn without reasoning — so the reply starts in
the answer's body. A next turn renders that reply the same way: nothing to give back (Rendered.tail 0). With tools
offered the off prompt ends at the generation prompt instead (Rendered.no_think): the template's call turn without
reasoning is `<|start|>assistant to=<tool><|message|>…`, so the reply writes its own header — a call's stays the
model's; the common scheduler gives it no thinking (budget 0: a ` to=self` header becomes ` to=user`, also later in the
reply).

Thinking budget / loop guard (the common scheduler's header mode: Chat.think_open the reasoning message's whole header
`<|start|>assistant to=self<|message|>` as token ids, think_end <|eom|>): only a reasoning body counts — the reply's
first header (` to=self<|message|>` after the generation prompt) and the later ones are followed token by token, a
header that leaves ` to=self` (answer, commentary, a tool) or one written inside an unclosed body ends the thinking; the
budget's or loop guard's <|eom|> comes inside the body (budget 1: ` to=self<|message|><|eom|>`, an empty reasoning
message); once the server closed the thinking or the budget is spent (budget 0: at once) a reasoning header the model
writes becomes the answer's (think_answer: "=self" → "=user", then <|message|> forced) — header positions only, so
`to=self` in body text stays text.

tool_choice required / named (FORCE_TOOL_CHOICE, boss 12-19: forced as the other engines force it; False = the
official servers' native decode — vLLM supports_required_and_named False, SGLang parses_required_natively): the call's
opening is a whole message as the template writes a call — `<|start|>assistant to=NAME<|message|><atem:function_calls>
\\n<atem:invoke name="NAME` (the name's last piece left to the model when it would merge with `">`) — forced where the
reply's header leaves ` to=self` (or after the reasoning's <|eom|>; thinking off: the same — with tools offered the
reply writes its own header, Rendered.no_think). The recipient is the tool's name, so required has one opening a tool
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
later reasoning message after "\\n", as SGLang and vLLM's non-streaming join); user, none → content; commentary →
dropped (the Glimmer profile of vLLM's parsers and the checkpoint's response_template; SGLang shows it as content —
COMMENTARY_CONTENT); a tool recipient → its <atem:invoke name="…"> … </atem:invoke> blocks are calls, emitted as each
closes: parameters by vLLM's regex, each value json.loads'ed when it parses, else the raw string (no schema typing —
the Glimmer profile), the name mapped back to an offered one as vLLM's _normalize_name (`get_weather.get_weather` →
`get_weather`); a tool body without one complete invoke gives nothing (vLLM). Without tools offered a tool body comes
back as content text (the common frame's rule). A reply that does not start with a header (text that cannot become
` to=NAME`) is content (SGLang's unframed prose); a header cut off at the reply's start is content, one after
<|start|> is dropped."""
import json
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
COMMENTARY_CONTENT = False                  # to=commentary bodies: dropped (vLLM Glimmer profile, response_template)
FORCE_TOOL_CHOICE = True                    # tool_choice required / named forced (boss 12-19); False: decoded natively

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
TEMPLATE_EFFORTS = ("low", "medium", "high", "xhigh")


# (proto/render.py reads the names above from this module when it is imported: after them)
from proto import render as hr  # noqa: E402
from proto.stream import Detok, add_call, qlog  # noqa: E402
from proto.tokens import SpanTokenizer  # noqa: E402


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
    next turn renders otherwise — none (the off form is the template's own); no_think: thinking off with tools
    offered — the reply writes its own header (a call's: ` to=<tool>`), the scheduler gives it no thinking (app.py:
    budget 0, no thinking header later)."""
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

    def template_vars(self, thinking, level):
        return dict(self.special, **template_vars(thinking, level))

    def template_kwargs(self, body):
        return tool_kwargs(body, dict(body.get("chat_template_kwargs") or {}))

    def render(self, messages, tools=None, thinking=True, level=EFFORT_DEFAULT, kwargs=None,
               add_generation_prompt=True):
        """→ Rendered. thinking on: the prompt ends with the generation prompt `<|start|>assistant` (the reply writes
        its header); off: + ` to=user<|message|>` (template text: the answer's header, so the reply is the answer) —
        with tools offered the generation prompt alone (no_think: the reply's header may name a tool, the scheduler
        keeps it from thinking)."""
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
            elif tools:
                reasoning = no_think = True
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


# ---- tool calls (vLLM muse_tool_parser.py, the Glimmer profile) --------------------------------------------------------
_RCPT = r"[A-Za-z0-9_.\-]+"
_HEADER_RCPT_RE = re.compile(r"to=(" + _RCPT + r")\Z")                 # a header's recipient, right before <|message|>
_BODY_HEADER_RE = re.compile(r"[^\S\n]*to=(" + _RCPT + r")\Z")         # a header written inside an unclosed body
_HOLD_TO_RE = re.compile(r"[^\S\n]*to=[A-Za-z0-9_.\-]*\Z")             # text that may still become such a header
_HOLD_WS_RE = re.compile(r"[^\S\n]+(?:to?)?\Z")                        # … or its start (" ", " t", " to")
_INVOKE_RE = re.compile(r"(<atem:invoke\b.*?</atem:invoke>)", re.DOTALL)
_NAME_RE = re.compile(r'<atem:invoke\b[^<>]*?\bname="([^"]+)"')
_PARAM_RE = re.compile(
    r'<atem:parameter\b[^<>]*?\bname="(?P<key>[^"]+)"[^<>]*?>(?P<value>.*?)</atem:parameter>', re.DOTALL)
_INVOKE_CLOSE = "</atem:invoke>"


def decode_value(raw):
    """a parameter's value: JSON when it parses, else the raw string (vLLM _decode_value; SGLang's; the
    response_template's json value parser with allow_non_json, strip false)"""
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, ValueError, RecursionError):
        return raw


def normalize_name(emitted, registered):
    """vLLM MuseToolParser._normalize_name: an emitted name back to an offered one — `head.head` → head; `head.x` → head
    when no offered name lives under `head.`; anything else as written."""
    if not registered or emitted in registered:
        return emitted
    head, sep, tail = emitted.partition(".")
    if sep and head in registered and (head == tail or not any(n.startswith(f"{head}.") for n in registered)):
        return head
    if qlog:
        qlog.warn("parse", f"tool name {emitted!r} matches no offered tool; passed through")
    return emitted


def parse_invoke(block, registered):
    """one complete <atem:invoke …>…</atem:invoke> → (name, arguments) or None (no name)"""
    m = _NAME_RE.search(block)
    if not m:
        return None
    args = {}
    for pm in _PARAM_RE.finditer(block):
        args[pm.group("key")] = decode_value(pm.group("value"))
    return normalize_name(m.group(1), registered), args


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
    the answer's body (the off form); tools: the request's tool list (None: tool bodies are content text); suppress:
    tool_choice "none" (calls dropped); max_calls: parallel_tool_calls false / named → the first call only."""

    def __init__(self, chat, thinking, tools=None, suppress=False, max_calls=None):
        self.c, self.tools, self.suppress = chat, (tools or None), bool(tools) and suppress
        self.names = {t["function"]["name"] for t in self.tools} if self.tools else set()
        self.max_calls, self.ncall = max_calls, 0
        self.det = Detok(chat, skip=False)
        self.saw_reasoning = False
        self.hdr, self.lead = [], True    # header ids; lead: a header with no <|start|> (could be unframed text)
        self.kind = self.pend = self.tbuf = None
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
        self.state, self.kind, self.pend, self.tbuf = "body", self._kind(rcpt), "", ""
        self.ncalls_body = 0
        if self.kind == "reasoning":
            if self.saw_reasoning and ev is not None:
                self._emit(ev, "reasoning", "\n")
            self.saw_reasoning = True

    def _deliver(self, ev, txt):
        if not txt:
            return
        if self.kind in ("reasoning", "content"):
            self._emit(ev, self.kind, txt)
        elif self.kind == "tool":
            self.tbuf += txt
            self._calls(ev)

    def _calls(self, ev):
        """complete invokes in the tool body so far → calls (text between them dropped)"""
        while _INVOKE_CLOSE in self.tbuf:
            m = _INVOKE_RE.search(self.tbuf)
            if m is None:  # a close without an open: drop up to it
                self.tbuf = self.tbuf[self.tbuf.index(_INVOKE_CLOSE) + len(_INVOKE_CLOSE):]
                continue
            self.tbuf = self.tbuf[m.end():]
            p = parse_invoke(m.group(1), self.names)
            if p is None:
                continue
            self.ncalls_body += 1
            if self.suppress or (self.max_calls is not None and self.ncall >= self.max_calls):
                continue
            add_call(ev, self.ncall, p[0], p[1])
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
        if self.kind == "tool" and not self.ncalls_body and qlog:
            qlog.warn("parse", "tool message without a complete <atem:invoke> (cut off?): no call")
        self.pend, self.tbuf, self.kind = "", "", None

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
        return ev
