"""prompts.py — the reference's / correctness gate's prompts (first user turn, the checkpoint's chat_template.jinja
rendered with plain jinja2 the way the server renders it: the template's default reasoning effort — xhigh — and a fixed
date so the ids never change). Used by tools/ref/mg15_ref.py on the node (tokenizers + jinja2 are in the image).
  short     a short arithmetic question (~0.5K tokens with the template's system preamble)
  ko_short  a short Korean question
  code      a short coding task
  image     one image + a question (the image: the vision reference's synth_image)
  video     one clip + a question (synth_video)
  doc_long  the checkpoint's model card + a question (> 2,048 tokens: past the sliding window of the S layers and of the
            drafter, so both window rules really cut)
A message's content is a string or a list of parts ({"type": "image" | "video" | "text"}) as the template takes them; the
template writes one <|patch|> / <|video|> per media part and the vision reference's item["text"] replaces it."""
import datetime
import os

import jinja2
import jinja2.ext

DATE = datetime.date(2026, 12, 19)
SHORT = ("The town library opens at nine in the morning and closes at six in the evening, but on Saturdays it closes "
         "two hours earlier. A student arrives at a quarter past three on a Saturday. How many minutes does she have "
         "before it closes?")
KO = "서울에서 부산까지 KTX로 얼마나 걸려? 짧게 답해줘."
CODE = ("Write a Python function `merge_intervals(intervals)` that merges overlapping closed intervals given as "
        "(start, end) pairs and returns them sorted. Include a short docstring and two doctest examples.")
IMAGE_Q = "Describe this image in one sentence."
VIDEO_Q = "What happens in this video? Answer in one sentence."
DOC_Q = ("\n\nWhich speculative decoding method does this model card recommend, and how is it served? Answer in two "
         "sentences.")
NAMES = ("short", "ko_short", "code", "image", "video", "doc_long")


def messages(name, model_dir):
    if name == "short":
        return [{"role": "user", "content": SHORT}]
    if name == "ko_short":
        return [{"role": "user", "content": KO}]
    if name == "code":
        return [{"role": "user", "content": CODE}]
    if name == "image":
        return [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": IMAGE_Q}]}]
    if name == "video":
        return [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": VIDEO_Q}]}]
    if name == "doc_long":
        card = open(os.path.join(model_dir, "README.md"), encoding="utf-8").read()
        return [{"role": "user", "content": card + DOC_Q}]
    raise SystemExit(f"prompts: unknown prompt {name}")


class _Generation(jinja2.ext.Extension):
    """HF's {% generation %} block: its body rendered as is"""
    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return jinja2.nodes.Scope(body).set_lineno(lineno)


def template(model_dir):
    env = jinja2.Environment(extensions=["jinja2.ext.loopcontrols", _Generation], trim_blocks=False,
                             lstrip_blocks=False)

    def raise_exception(m):
        raise ValueError(m)

    env.globals.update(raise_exception=raise_exception, strftime_now=lambda f: DATE.strftime(f))
    return env.from_string(open(os.path.join(model_dir, "chat_template.jinja"), encoding="utf-8").read())


def render(tmpl, msgs, **kw):
    return tmpl.render(messages=msgs, add_generation_prompt=True, bos_token="<|begin_of_text|>", **kw)
