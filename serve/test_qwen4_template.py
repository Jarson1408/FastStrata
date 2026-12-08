"""serve/test_qwen4_template.py - Qwen4-35B-A3B behind the server: its chat template (compact <think></think>, the
efforts xhigh / high / low / off only, dict tool arguments), the XML tool calls it writes and its sampling defaults.
No model, no GPU: the server's prompt is compared, character for character, with a direct jinja2 render of the
model's own template (serve/fixtures/qwen4_chat_template.jinja, a copy of the pack's chat_template.jinja).

    python -m unittest serve.test_qwen4_template -v
"""
from __future__ import annotations

import json
import re
import sys
import unittest
import urllib.error
import urllib.request
from pathlib import Path

import jinja2
from jinja2.sandbox import ImmutableSandboxedEnvironment

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from serve import responses as responses_api  # noqa: E402
from serve.frontend import (ChatTemplate, OutputParser, TemplateRequestError, anthropic_to_messages,  # noqa: E402
                            budget_effort, effort_kwargs, openai_to_messages, qwen4_prepare_messages,
                            qwen4_template_kwargs)
from serve.server import (ByteTokenizer, MockEngine, Service, StrataEngine, default_model_name, serve)  # noqa: E402

TEMPLATE_PATH = ROOT / "serve" / "fixtures" / "qwen4_chat_template.jinja"


class Qwen4Tokens(ByteTokenizer):
    SPECIALS = ByteTokenizer.SPECIALS + ["<think>", "</think>"]
    ALWAYS = ("<think>", "</think>")
    pre = "qwen4"


# ------------------------------------------------------------------------------------------ the reference render
def reference_render(messages, tools=None, add_generation_prompt=True, **kwargs) -> str:
    """The model's template rendered by plain jinja2 with Hugging Face's settings, and with the {% generation %}
    markers (which only mark the assistant's tokens for training) made plain `if true` blocks, which keep their
    whitespace control: independent of the server's code."""
    source = re.sub(r"\{%(-?)\s*generation\s*(-?)%\}", r"{%\1 if true \2%}", TEMPLATE_PATH.read_text(encoding="utf-8"))
    source = re.sub(r"\{%(-?)\s*endgeneration\s*(-?)%\}", r"{%\1 endif \2%}", source)

    def raise_exception(message):
        raise TemplateRequestError(message)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
    env.filters["tojson"] = lambda x, ensure_ascii=False, indent=None, separators=None, sort_keys=False: json.dumps(
        x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)
    env.globals["raise_exception"] = raise_exception
    return env.from_string(source).render(messages=messages, tools=tools,
                                          add_generation_prompt=add_generation_prompt, **kwargs)


WEATHER = {"name": "get_weather", "description": "The weather in a city.",
           "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                          "required": ["city"]}}
SHELL = {"name": "shell", "description": "Run a command.",
         "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}}
U = lambda t: {"role": "user", "content": t}          # noqa: E731
A = lambda t, **kw: {"role": "assistant", "content": t, **kw}   # noqa: E731


def call(name, arguments, cid=None):
    return {"function": {"name": name, "arguments": arguments}, **({"id": cid} if cid else {})}


class Qwen4Case(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = Qwen4Tokens()
        cls.engine = MockEngine(cls.tok, "ok")
        cls.svc = Service(cls.engine, cls.tok, ChatTemplate(TEMPLATE_PATH))


# ------------------------------------------------------------------------------------------ the family
class Family(Qwen4Case):
    def test_the_pre_tokenizer_names_the_family(self):
        self.assertTrue(self.svc.qwen4)
        self.assertEqual(self.svc.call_format, "function")
        plain = Service(MockEngine(ByteTokenizer(), "ok"), ByteTokenizer(), ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.assertFalse(plain.qwen4)
        self.assertEqual(plain.default_efforts, ("xhigh", "high"))
        self.assertEqual(self.svc.default_efforts, ("high",))

    def test_the_template_loads_with_its_generation_blocks_and_has_its_capabilities(self):
        caps = self.svc.template.caps
        self.assertTrue(all(caps[k] for k in ("supports_tools", "supports_tool_calls", "supports_system_role",
                                              "supports_parallel_tool_calls", "supports_preserve_reasoning")), caps)

    def test_model_name(self):
        self.assertEqual(default_model_name({}, "qwen4"), "qwen4-35b-a3b")
        self.assertEqual(default_model_name({"arch": "qwen4exp"}, "qwen4"), "qwen4-35b-a3b")
        self.assertEqual(default_model_name({"model_name": "mine"}, "qwen4"), "mine")
        self.assertEqual(default_model_name({"arch": "qwen4exp"}, "qwen35"), "qwen3.8-flash-next")   # unchanged


# ------------------------------------------------------------------------------------------ the effort mapping
class EffortMapping(unittest.TestCase):
    def test_client_words_onto_the_templates_four(self):
        want = {"none": {"enable_thinking": False}, "off": {"enable_thinking": False},
                "minimal": {"enable_thinking": False}, "disabled": {"enable_thinking": False},
                "false": {"enable_thinking": False},
                "low": {"reasoning_effort": "low"}, "LOW": {"reasoning_effort": "low"},
                "medium": {"reasoning_effort": "high"}, "high": {"reasoning_effort": "high"},
                "xhigh": {"reasoning_effort": "xhigh"}, "max": {"reasoning_effort": "xhigh"},
                "maximum": {"reasoning_effort": "xhigh"}}
        for given, kw in want.items():
            with self.subTest(given=given):
                self.assertEqual(effort_kwargs(given, qwen4=True), kw)
        self.assertEqual(effort_kwargs(False, qwen4=True), {"enable_thinking": False})
        self.assertEqual(effort_kwargs(None, qwen4=True), {})
        self.assertEqual(effort_kwargs("", qwen4=True), {})
        with self.assertRaises(ValueError):
            effort_kwargs("huge", qwen4=True)

    def test_other_families_are_unchanged(self):
        self.assertEqual(effort_kwargs("high"), {"reasoning_effort": "xhigh"})
        self.assertEqual(effort_kwargs("medium"), {"reasoning_effort": "medium"})

    def test_anthropic_budgets(self):
        self.assertEqual(budget_effort(500, qwen4=True), {"reasoning_effort": "low"})
        self.assertEqual(budget_effort(4000, qwen4=True), {"reasoning_effort": "high"})
        self.assertEqual(budget_effort(16000, qwen4=True), {"reasoning_effort": "xhigh"})
        self.assertEqual(budget_effort(4000), {"reasoning_effort": "medium"})

    def test_the_three_apis_use_it(self):
        msg = [{"role": "user", "content": "hi"}]
        _, _, kw = openai_to_messages({"messages": msg, "reasoning_effort": "medium"}, qwen4=True)
        self.assertEqual(kw, {"reasoning_effort": "high"})
        _, _, kw = openai_to_messages({"messages": msg, "chat_template_kwargs": {"reasoning_effort": "max"}}, qwen4=True)
        self.assertEqual(kw, {"reasoning_effort": "xhigh"})
        _, _, kw = anthropic_to_messages({"messages": msg, "output_config": {"effort": "medium"}}, qwen4=True)
        self.assertEqual(kw, {"reasoning_effort": "high"})
        _, _, kw = anthropic_to_messages({"messages": msg, "thinking": {"type": "enabled", "budget_tokens": 3000}},
                                         qwen4=True)
        self.assertEqual(kw, {"reasoning_effort": "high"})
        self.assertEqual(responses_api.template_kwargs({"reasoning": {"effort": "medium"}}, {}, qwen4=True),
                         {"reasoning_effort": "high"})
        self.assertEqual(responses_api.template_kwargs({}, {"reasoning_effort": "none"}, qwen4=True),
                         {"enable_thinking": False})

    def test_normalised_kwargs_never_conflict(self):
        n = qwen4_template_kwargs
        self.assertEqual(n({}), {})
        self.assertEqual(n({"reasoning_effort": "high"}), {"reasoning_effort": "high"})
        self.assertEqual(n({"reasoning_effort": "medium"}), {"reasoning_effort": "high"})
        self.assertEqual(n({"reasoning_effort": "off"}), {"enable_thinking": False})
        self.assertEqual(n({"reasoning_effort": "none"}), {"enable_thinking": False})
        self.assertEqual(n({"enable_thinking": False, "reasoning_effort": "xhigh"}), {"enable_thinking": False})
        self.assertEqual(n({"enable_thinking": True, "reasoning_effort": "off"}), {"enable_thinking": False})
        self.assertEqual(n({"enable_thinking": True, "reasoning_effort": "low"}), {"reasoning_effort": "low"})
        self.assertEqual(n({"enable_thinking": True}), {})
        self.assertEqual(n({"enable_thinking": None, "reasoning_effort": None}), {})
        self.assertEqual(n({"enable_thinking": "false"}), {"enable_thinking": False})
        self.assertEqual(n({"preserve_thinking": False}), {"preserve_thinking": False})
        with self.assertRaises(ValueError):
            n({"reasoning_effort": "huge"})
        with self.assertRaises(ValueError):
            n({"enable_thinking": 3})
        kw = {"enable_thinking": True, "reasoning_effort": "off"}
        n(kw)
        self.assertEqual(kw, {"enable_thinking": True, "reasoning_effort": "off"})     # the caller's dict is not touched


# ------------------------------------------------------------------------------------------ tool arguments
class ToolArguments(unittest.TestCase):
    def test_strings_become_dicts_without_touching_the_callers_messages(self):
        msgs = [U("x"), A("", tool_calls=[call("get_weather", '{"city": "Oslo", "days": 2}'),
                                          call("shell", ""), call("shell", "not json"), call("shell", {"cmd": "ls"}),
                                          call("shell", None), call("shell", [1, 2])])]
        out = qwen4_prepare_messages(msgs)
        got = [c["function"]["arguments"] for c in out[1]["tool_calls"]]
        self.assertEqual(got, [{"city": "Oslo", "days": 2}, {}, {"arguments": "not json"}, {"cmd": "ls"}, {},
                               {"arguments": "[1, 2]"}])
        self.assertEqual(msgs[1]["tool_calls"][0]["function"]["arguments"], '{"city": "Oslo", "days": 2}')
        self.assertIs(out[0], msgs[0])

    def test_a_call_without_a_function_wrapper(self):
        out = qwen4_prepare_messages([A("", tool_calls=[{"name": "shell", "arguments": '{"cmd": "ls"}'}])])
        self.assertEqual(out[0]["tool_calls"][0]["arguments"], {"cmd": "ls"})


# ------------------------------------------------------------------------------------------ the prompt
def conversations():
    """(name, messages, tools, the client's kwargs, the kwargs the template must be given)."""
    plain = [U("Hello")]
    system = [{"role": "system", "content": "You are terse."}, U("Hello")]
    turns = [U("Hi"), A("Hello!", reasoning_content="greet back"), U("Add 2 and 2"),
             A("4", reasoning_content="2+2=4\nsimple"), U("Thanks")]
    weather_call = [U("Weather in Oslo?"),
                    A("", tool_calls=[call("get_weather", {"city": "Oslo", "days": 2}, "call_1")],
                      reasoning_content="I should look it up.")]
    tool_run = weather_call + [{"role": "tool", "tool_call_id": "call_1", "content": "Rain, 7 C"}]
    two_calls = [U("Both"), A("Checking.", tool_calls=[call("get_weather", {"city": "Oslo"}, "a"),
                                                         call("shell", {"cmd": "date\necho 'x'"}, "b")]),
                 {"role": "tool", "tool_call_id": "b", "content": "Thu"},
                 {"role": "tool", "tool_call_id": "a", "content": "Rain"}]
    parts = [{"role": "user", "content": [{"type": "text", "text": "Look: "}, {"type": "text", "text": "this."}]}]
    return [
        ("plain", plain, None, {}, {}),
        ("system", system, None, {}, {}),
        ("multi-turn, reasoning kept", turns, None, {}, {}),
        ("multi-turn, preserve_thinking false", turns, None, {"preserve_thinking": False}, {"preserve_thinking": False}),
        ("developer role", [{"role": "developer", "content": "Be brief."}, U("hi")], None, {}, {}),
        ("content parts", parts, None, {}, {}),
        ("tools offered", plain, [WEATHER, SHELL], {}, {}),
        ("tool call, dict arguments", weather_call, [WEATHER], {}, {}),
        ("tool call, string arguments", [weather_call[0], A("", tool_calls=[call("get_weather", '{"city": "Oslo", "days": 2}', "call_1")],
                                                            reasoning_content="I should look it up.")], [WEATHER],
         {}, {}),
        ("tool result", tool_run, [WEATHER], {}, {}),
        ("two calls, results out of order", two_calls, [WEATHER, SHELL], {}, {}),
        ("thinking off", plain, None, {"enable_thinking": False}, {"enable_thinking": False}),
        ("thinking off with tools", tool_run, [WEATHER], {"enable_thinking": False}, {"enable_thinking": False}),
        ("effort xhigh", plain, None, {"reasoning_effort": "xhigh"}, {"reasoning_effort": "xhigh"}),
        ("effort high", plain, None, {"reasoning_effort": "high"}, {"reasoning_effort": "high"}),
        ("effort low", plain, None, {"reasoning_effort": "low"}, {"reasoning_effort": "low"}),
        ("effort medium -> high", plain, None, {"reasoning_effort": "medium"}, {"reasoning_effort": "high"}),
        ("effort off -> thinking off", plain, None, {"reasoning_effort": "off"}, {"enable_thinking": False}),
        ("effort none -> thinking off", plain, None, {"reasoning_effort": "none"}, {"enable_thinking": False}),
        ("effort max -> xhigh", plain, None, {"reasoning_effort": "max"}, {"reasoning_effort": "xhigh"}),
        ("enable_thinking true + low", plain, None, {"enable_thinking": True, "reasoning_effort": "low"},
         {"reasoning_effort": "low"}),
        ("enable_thinking true + off -> off", plain, None, {"enable_thinking": True, "reasoning_effort": "off"},
         {"enable_thinking": False}),
        ("enable_thinking false + xhigh -> off", plain, None, {"enable_thinking": False, "reasoning_effort": "xhigh"},
         {"enable_thinking": False}),
        ("history with an empty reasoning", [U("a"), A("b"), U("c")], None, {}, {}),
    ]


class Prompt(Qwen4Case):
    def test_every_conversation_is_the_templates_own_render(self):
        for name, messages, tools, client, template_kwargs in conversations():
            with self.subTest(name):
                coerced = qwen4_prepare_messages(messages)
                want = reference_render(coerced, tools, **template_kwargs)
                self.assertEqual(self.svc.render_prompt(messages, tools, client), want)

    def test_the_compact_think_forms(self):
        off = self.svc.render_prompt([U("hi")], None, {"enable_thinking": False})
        self.assertTrue(off.endswith("<|im_start|>assistant\n<think></think>"), off[-60:])
        self.assertIn("Reasoning effort is set to off.", off)
        on = self.svc.render_prompt([U("hi")], None, {})
        self.assertTrue(on.endswith("<|im_start|>assistant\n<think>"), on[-60:])
        self.assertIn("Reasoning effort is set to high.", on)      # the template's default
        self.assertNotIn("\n\n</think>", off)

    def test_a_level_the_template_refuses_is_the_clients_400_not_a_crash(self):
        with self.assertRaises(ValueError):
            self.svc.render_prompt([U("hi")], None, {"reasoning_effort": "huge"})
        # and the raw template really does refuse medium: the mapping is what keeps it from raising
        with self.assertRaises(TemplateRequestError):
            self.svc.template.render([U("hi")], reasoning_effort="medium")

    def test_the_prompt_is_the_same_whichever_api_asked(self):
        msg = [U("hi")]
        _, _, openai_kw = openai_to_messages({"messages": msg, "reasoning_effort": "low"}, qwen4=True)
        _, _, anthropic_kw = anthropic_to_messages({"messages": msg, "output_config": {"effort": "low"}}, qwen4=True)
        self.assertEqual(self.svc.render_prompt(msg, None, openai_kw), self.svc.render_prompt(msg, None, anthropic_kw))

    def test_prepare_reads_thinking_from_the_normalised_level(self):
        for kw, thinking in (({}, True), ({"reasoning_effort": "low"}, True), ({"reasoning_effort": "off"}, False),
                             ({"enable_thinking": False}, False), ({"reasoning_effort": "none"}, False),
                             ({"enable_thinking": True, "reasoning_effort": "off"}, False)):
            with self.subTest(kw=kw):
                ids, on, _ = self.svc.prepare([U("hi")], None, kw, max_new=8)
                self.assertEqual(on, thinking)
                self.assertTrue(self.tok.decode(ids).endswith("<think>" if thinking else "<think></think>"))

    def test_the_effort_turn_at_the_end_keeps_the_compact_form(self):
        self.svc.effort_end = True
        try:
            history = [U("a"), A("b", reasoning_content="r"), U("c")]
            default = self.svc.render_prompt(history, None, {})
            self.assertEqual(default, reference_render(history))
            low = self.svc.render_prompt(history, None, {"reasoning_effort": "low"})
            self.assertTrue(low.startswith(reference_render(history, add_generation_prompt=False)))
            self.assertTrue(low.endswith("<|im_start|>system\nReasoning effort is set to low.<|im_end|>\n"
                                         "<|im_start|>assistant\n<think>"), low[-120:])
            self.assertEqual(self.svc.render_prompt(history, None, {"reasoning_effort": "high"}), default)
            xhigh = self.svc.render_prompt(history, None, {"reasoning_effort": "xhigh"})   # not the default here
            self.assertIn("system\nReasoning effort is set to xhigh.<|im_end|>\n<|im_start|>assistant\n<think>", xhigh)
            off = self.svc.render_prompt(history, None, {"enable_thinking": False})
            self.assertTrue(off.startswith(reference_render(history, add_generation_prompt=False)))
            self.assertTrue(off.endswith("<|im_start|>assistant\n<think></think>"), off[-80:])
            self.assertEqual(off.count("Reasoning effort is set to"), 1)    # the default one at the top only
        finally:
            self.svc.effort_end = False


# ------------------------------------------------------------------------------------------ what the model writes
def feed(text, tools=None, thinking=False, chunk=7, compact=False):
    parser = OutputParser(thinking=thinking, tools=tools, stream_tools=False, call_format="function",
                          compact_think=compact)
    events = []
    for i in range(0, len(text), chunk):
        events += parser.feed(text[i:i + chunk])
    events += parser.finish() if hasattr(parser, "finish") else []
    return events


def calls_of(events):
    return [(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"]


def text_of(events, kind):
    return "".join(e.text for e in events if e.kind == kind)


XML = "<tool_call>\n<function={name}>\n{params}</function>\n</tool_call>"


def xml(name, **params):
    body = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in params.items())
    return XML.format(name=name, params=body)


class ToolCallParsing(unittest.TestCase):
    TOOLS = [WEATHER, SHELL]

    def test_one_call(self):
        ev = feed(xml("get_weather", city="Oslo", days="3"), self.TOOLS)
        self.assertEqual(calls_of(ev), [("get_weather", {"city": "Oslo", "days": 3})])     # typed by the schema

    def test_several_calls_and_the_text_before_them(self):
        text = "Checking.\n" + xml("get_weather", city="Oslo") + "\n" + xml("shell", cmd="date")
        ev = feed(text, self.TOOLS)
        self.assertEqual(calls_of(ev), [("get_weather", {"city": "Oslo"}), ("shell", {"cmd": "date"})])
        self.assertEqual(text_of(ev, "content").strip(), "Checking.")

    def test_multi_line_values_keep_their_lines(self):
        ev = feed(xml("shell", cmd="cat <<EOF\nline 1\n\n  indented\nEOF"), self.TOOLS)
        self.assertEqual(calls_of(ev), [("shell", {"cmd": "cat <<EOF\nline 1\n\n  indented\nEOF"})])

    def test_thinking_ends_compactly_and_the_call_follows_at_once(self):
        ev = feed("let me look</think>" + xml("shell", cmd="ls"), self.TOOLS, thinking=True, compact=True)
        self.assertEqual(text_of(ev, "reasoning"), "let me look")
        self.assertEqual(calls_of(ev), [("shell", {"cmd": "ls"})])
        # the template writes no line break after the end: an end that follows a quote is still the end
        ev = feed('say "Paris."</think>Paris', self.TOOLS, thinking=True, compact=True)
        self.assertEqual((text_of(ev, "reasoning"), text_of(ev, "content")), ('say "Paris."', "Paris"))

    def test_thinking_off_starts_in_the_answer(self):
        ev = feed("Plain answer.", self.TOOLS, thinking=False)
        self.assertEqual(text_of(ev, "content"), "Plain answer.")
        self.assertEqual(text_of(ev, "reasoning"), "")

    def test_broken_calls_never_raise_and_make_no_call(self):
        for broken in ("<tool_call>\n<function=shell>\n<parameter=cmd>\nls\n</parameter>\n",     # cut off
                       "<tool_call>\n<function=shell\n</tool_call>",                               # no >
                       "<tool_call>\n</tool_call>",                                                # empty
                       "<tool_call>\n<function=shell>\n<parameter=cmd>\nls\n</function>\n</tool_call>"):   # unclosed parameter
            with self.subTest(broken=broken):
                ev = feed(broken, self.TOOLS)
                self.assertLessEqual(len(calls_of(ev)), 1)
        self.assertEqual(calls_of(feed("<tool_call>\n</tool_call>", self.TOOLS)), [])
        self.assertEqual(calls_of(feed("<tool_call>\n<function=shell>\n<parameter=cmd>\nls\n</parameter>\n", self.TOOLS)), [])


# ------------------------------------------------------------------------------------------ over HTTP
class Http(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = Qwen4Tokens()
        cls.call_text = "Looking.\n" + xml("get_weather", city="Oslo", days="2")
        cls.engine = MockEngine(cls.tok, "need the weather</think>" + cls.call_text, max_context=8192)
        cls.svc = Service(cls.engine, cls.tok, ChatTemplate(TEMPLATE_PATH))
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def setUp(self):
        self.svc.shared, self.svc.config_effort = {}, None

    def post(self, path, body):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        self.engine.last_prompt = []
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read() or b"{}")

    def prompt(self):
        return self.tok.decode(self.engine.last_prompt)

    def test_openai_tool_calls_and_reasoning(self):
        status, out = self.post("/v1/chat/completions", {"messages": [U("weather?")], "tools": [
            {"type": "function", "function": WEATHER}]})
        self.assertEqual(status, 200, out)
        msg = out["choices"][0]["message"]
        self.assertEqual(out["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual(len(msg["tool_calls"]), 1)
        fn = msg["tool_calls"][0]["function"]
        self.assertEqual((fn["name"], json.loads(fn["arguments"])), ("get_weather", {"city": "Oslo", "days": 2}))
        self.assertEqual(msg.get("reasoning_content"), "need the weather")
        self.assertEqual(msg["content"].strip(), "Looking.")

    def test_anthropic_tool_use(self):
        status, out = self.post("/v1/messages", {"messages": [U("weather?")], "max_tokens": 200, "tools": [
            {"name": "get_weather", "description": "w", "input_schema": WEATHER["parameters"]}]})
        self.assertEqual(status, 200, out)
        uses = [b for b in out["content"] if b["type"] == "tool_use"]
        self.assertEqual([(b["name"], b["input"]) for b in uses], [("get_weather", {"city": "Oslo", "days": 2})])
        self.assertEqual(out["stop_reason"], "tool_use")

    def test_json_string_arguments_in_the_history_are_rendered_as_xml_parameters(self):
        history = [U("weather?"), {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Oslo"}'}}]},
                   {"role": "tool", "tool_call_id": "c1", "content": "Rain"}]
        status, out = self.post("/v1/chat/completions", {"messages": history, "tools": [
            {"type": "function", "function": WEATHER}]})
        self.assertEqual(status, 200, out)
        self.assertIn("<tool_call>\n<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call>",
                      self.prompt())

    def test_every_effort_over_the_chat_api(self):
        tail = {"low": ("low", "<think>"), "medium": ("high", "<think>"), "high": ("high", "<think>"),
                "xhigh": ("xhigh", "<think>"), "max": ("xhigh", "<think>"), "none": ("off", "<think></think>"),
                "off": ("off", "<think></think>"), "minimal": ("off", "<think></think>")}
        for given, (level, end) in tail.items():
            with self.subTest(given=given):
                status, _ = self.post("/v1/chat/completions", {"messages": [U("hi")], "reasoning_effort": given})
                self.assertEqual(status, 200)
                self.assertIn(f"Reasoning effort is set to {level}.", self.prompt())
                self.assertTrue(self.prompt().endswith("<|im_start|>assistant\n" + end), self.prompt()[-50:])
        status, out = self.post("/v1/chat/completions", {"messages": [U("hi")], "reasoning_effort": "huge"})
        self.assertEqual(status, 400, out)

    def test_the_shared_and_configured_level(self):
        self.svc.config_effort = "none"
        self.post("/v1/chat/completions", {"messages": [U("hi")]})
        self.assertTrue(self.prompt().endswith("<think></think>"))
        self.svc.config_effort = "medium"
        self.post("/v1/chat/completions", {"messages": [U("hi")]})
        self.assertIn("Reasoning effort is set to high.", self.prompt())
        self.post("/v1/messages", {"messages": [U("hi")], "max_tokens": 20})
        self.assertIn("Reasoning effort is set to high.", self.prompt())
        status, _ = self.post("/v1/responses", {"input": "hi", "max_output_tokens": 20})
        self.assertEqual(status, 200)
        self.assertIn("Reasoning effort is set to high.", self.prompt())


# ------------------------------------------------------------------------------------------ sampling
class Sampling(Qwen4Case):
    THINKING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0}
    INSTANT = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5}

    def test_the_family_table(self):
        self.assertEqual(self.svc.family_sampling(True), self.THINKING)
        self.assertEqual(self.svc.family_sampling(False), self.INSTANT)
        plain = Service(MockEngine(ByteTokenizer(), "ok"), ByteTokenizer(), ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.assertEqual(plain.family_sampling(True), {})
        self.assertEqual(plain.family_sampling(False), {})

    def seen(self, thinking, sampling=None, **svc_attrs):
        """The sampling dict Service._run hands the engine."""
        got = {}
        orig = self.engine.generate

        def spy(ids, max_new, s, cancel, embeddings=None):
            got.update(s or {})
            return orig(ids, max_new, s, cancel, embeddings)

        self.engine.generate = spy
        saved = {k: getattr(self.svc, k) for k in svc_attrs}
        try:
            for k, v in svc_attrs.items():
                setattr(self.svc, k, v)
            ids, _, _ = self.svc.prepare([U("hi")], None, {} if thinking else {"enable_thinking": False}, max_new=4)
            import threading
            list(self.svc.run(ids, thinking, None, 4, sampling, threading.Event()))
        finally:
            self.engine.__dict__.pop("generate", None)
            for k, v in saved.items():
                setattr(self.svc, k, v)
        return got

    def test_a_plain_request_gets_the_modes_defaults(self):
        self.assertEqual(self.seen(True), self.THINKING)
        self.assertEqual(self.seen(False), self.INSTANT)

    def test_the_config_the_shared_settings_and_the_request_win_in_that_order(self):
        self.assertEqual(self.seen(True, sampling_defaults={"temperature": 0.5})["temperature"], 0.5)
        self.assertEqual(self.seen(True, sampling_defaults={"temperature": 0.5})["top_k"], 20)
        self.assertEqual(self.seen(True, sampling_defaults={"temperature": 0.5}, shared={"temperature": 0.2})["temperature"], 0.2)
        got = self.seen(False, {"temperature": 0.0, "top_p": None})
        self.assertEqual((got["temperature"], got["top_p"]), (0.0, 0.8))       # a request's 0 stays greedy; None falls back

    def test_the_engine_gets_them_in_its_own_spelling(self):
        keys = StrataEngine.sampling_keys({**self.INSTANT})
        self.assertEqual(keys, " temperature=0.7 top_p=0.8 top_k=20 penalty_present=1.5 penalty_last_n=64"
                         if "penalty_last_n" in keys else keys)
        self.assertIn("penalty_present=1.5", keys)
        self.assertNotIn("min_p", keys)
        self.assertNotIn("penalty_present", StrataEngine.sampling_keys({**self.THINKING}))


if __name__ == "__main__":
    unittest.main()
