import hashlib
import json
import os
import re
import time
import uuid
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from string import Template
from typing import Any, Literal

import duckdb
import yaml
from openinference.semconv.resource import ResourceAttributes
from openinference.semconv.trace import OpenInferenceSpanKindValues as SpanKind
from openinference.semconv.trace import SpanAttributes as Attr
from opentelemetry.context import Context
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor, SpanExporter
from opentelemetry.sdk.trace.id_generator import RandomIdGenerator
from opentelemetry.trace import (
    NonRecordingSpan,
    Span,
    SpanContext,
    Status,
    StatusCode,
    TraceFlags,
    Tracer,
    format_span_id,
    format_trace_id,
    set_span_in_context,
)
from pydantic import BaseModel, ConfigDict, ValidationError

from thesischeck import store
from thesischeck.config import TOOL_ROLES, Config, ConfigError, Limits, Role

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"
PROMPT_LOCK = "prompts.lock"
FAKE_PREFIX = "fake/"
FAKE_NO_TOOLS = "fake/no-tools"
FAKE_CLOUD_PREFIX = "fake/cloud-"
LOCAL_PROVIDERS = frozenset({"ollama", "ollama_chat", "lm_studio", "llamafile"})
# Ollama runs a model with one of these tag endings on its own servers.
OLLAMA_CLOUD_TAGS = ("-cloud", ":cloud")
CACHE_FOLDER = "llm"
FAKE_PRICE_IN = 1e-6
FAKE_PRICE_OUT = 2e-6
FAKE_EMBED_DIM = 8
EMBED_ROLE = "embed"
EMBED_PROMPT_VERSION = "none"
# The exporter retries until its timeout, so this bounds the exit of a command without Phoenix.
OTLP_TIMEOUT_S = 2.0


class SchemaError(ValueError):
    pass


BudgetKind = Literal["steps", "cost", "tokens"]
SpanAttrs = Mapping[str, str | int | float | bool]


class BudgetError(RuntimeError):
    def __init__(self, message: str, kind: BudgetKind) -> None:
        super().__init__(message)
        self.kind: BudgetKind = kind


class PrivacyError(RuntimeError):
    pass


class Prompt(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    version: str
    text: str


class Tool(BaseModel):
    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    name: str
    description: str
    args: type[BaseModel]
    call: Callable[[Any], str]


class ToolCall(BaseModel):
    id: str
    name: str
    arguments: str


class Reply(BaseModel):
    content: str
    tool_calls: list[ToolCall] = []
    tokens_in: int = 0
    tokens_out: int = 0
    tokens_cached: int = 0
    cost_usd: float = 0.0


class FakeCall(BaseModel):
    model: str
    messages: list[dict[str, Any]]
    tools: list[str]


class FakeScript(BaseModel):
    """Replies that `fake/` models return in order, and the calls they received."""

    replies: list[Reply]
    calls: list[FakeCall] = []


class RunResult[T: BaseModel](BaseModel):
    result: T
    cost_usd: float
    tokens_in: int
    tokens_out: int
    steps: int


class Session(BaseModel):
    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    config: Config
    con: duckdb.DuckDBPyConnection
    tracer: Tracer
    run_id: str | None = None
    script: FakeScript | None = None

    def with_limits(
        self,
        max_steps: int | None = None,
        max_cost_usd: float | None = None,
        max_tokens: int | None = None,
    ) -> "Session":
        changes = {
            key: value
            for key, value in {
                "max_steps": max_steps,
                "max_cost_usd": max_cost_usd,
                "max_tokens": max_tokens,
            }.items()
            if value is not None
        }
        limits = Limits.model_validate({**self.config.limits.model_dump(), **changes})
        return self.model_copy(update={"config": self.config.model_copy(update={"limits": limits})})


def load_prompt(name: str, prompts_dir: Path = PROMPTS_DIR) -> Prompt:
    raw = (prompts_dir / f"{name}.md").read_text(encoding="utf-8")
    match = re.match(r"^---\n(.*?)\n---\n(.*)$", raw, re.DOTALL)
    if match is None:
        raise ValueError(f"Prompt {name} has no front matter.")
    meta = yaml.safe_load(match[1]) or {}
    if "version" not in meta:
        raise ValueError(f"Prompt {name} has no version in its front matter.")
    return Prompt(name=name, version=str(meta["version"]), text=match[2].strip())


def fill_prompt(prompt: Prompt, values: dict[str, str]) -> Prompt:
    return prompt.model_copy(update={"text": Template(prompt.text).substitute(values)})


def import_litellm() -> Any:
    # Without this flag LiteLLM downloads its model price map at import time.
    os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    import litellm

    return litellm


def supports_tools(model: str) -> bool:
    if model.startswith(FAKE_PREFIX):
        return model != FAKE_NO_TOOLS
    return bool(import_litellm().supports_function_calling(model=model))


def get_model(config: Config, role: Role | Literal["embed"]) -> str:
    return config.models.embed if role == EMBED_ROLE else config.models.for_role(role)


def is_local_model(model: str) -> bool:
    # Only the cloud checks read the loose name. A loose provider match would make more names local.
    name = model.strip().lower()
    if model.startswith(FAKE_PREFIX):
        return not name.startswith(FAKE_CLOUD_PREFIX)
    return model.split("/", 1)[0] in LOCAL_PROVIDERS and not name.endswith(OLLAMA_CLOUD_TAGS)


def is_local(config: Config, role: Role | Literal["embed"]) -> bool:
    """Return True when the model of `role` runs on this machine."""
    return is_local_model(get_model(config, role))


def check_private(config: Config, role: Role | Literal["embed"], private: bool) -> None:
    if private and not is_local(config, role):
        raise PrivacyError(
            f"The {role} model {get_model(config, role)} is not local. "
            "A private call needs a local model."
        )


def check_price(model: str) -> None:
    """Raise ConfigError when `model` is remote and LiteLLM has no price for it."""
    if model.startswith(FAKE_PREFIX) or is_local_model(model):
        return
    litellm = import_litellm()
    try:
        litellm.get_model_info(model)
    except litellm.ModelNotMappedError as error:
        raise ConfigError(
            f"LiteLLM has no price for {model}, so its cost cannot be capped. Use another model."
        ) from error


def get_cost(model: str, response: Any) -> float:
    """Return the cost of a LiteLLM response in USD. A local model costs 0."""
    if is_local_model(model):
        return 0.0
    cost = response._hidden_params.get("response_cost")
    if cost is None:
        cost = import_litellm().completion_cost(completion_response=response)
    return float(cost)


def check_models(config: Config) -> None:
    """Raise ConfigError when a model cannot do its role.

    A role that runs tools needs tool calling, and a remote model needs a LiteLLM price.
    """
    for role in TOOL_ROLES:
        model = config.models.for_role(role)
        if not supports_tools(model):
            raise ConfigError(f"The {role} role needs a model with tool calling. {model} has none.")
    for model in config.models.model_dump().values():
        check_price(model)


def now() -> datetime:
    return datetime.now(UTC)


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def schema_version(schema: type[BaseModel] | None) -> str:
    if schema is None:
        return "none"
    return sha256(json.dumps(schema.model_json_schema(), sort_keys=True))[:16]


def cache_key(role: str, model: str, prompt_hash: str, schema_ver: str) -> str:
    return sha256(json.dumps([role, model, prompt_hash, schema_ver]))


def cache_file(cache_path: Path, key: str) -> Path:
    return cache_path / CACHE_FOLDER / key[:2] / f"{key}.json"


def read_cache(cache_path: Path, key: str) -> dict[str, Any] | None:
    path = cache_file(cache_path, key)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def write_cache(cache_path: Path, key: str, payload: dict[str, Any]) -> None:
    path = cache_file(cache_path, key)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f"{key}.{uuid.uuid4().hex}.tmp")
    temp.write_text(json.dumps(payload), encoding="utf-8")
    # On Windows `replace` fails while a reader holds the target, and `rename` fails if the target
    # exists. The key fixes the request, so the entry of the first writer stays.
    try:
        temp.rename(path)
    except FileExistsError:
        temp.unlink()


def tool_spec(tool: Tool) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.args.model_json_schema(),
        },
    }


def schema_instruction(schema: type[BaseModel]) -> str:
    return (
        "Reply with one JSON object and nothing else. It must match this JSON schema:\n"
        + json.dumps(schema.model_json_schema(), sort_keys=True)
    )


def describe_errors(error: ValidationError) -> str:
    """Return one part per error, without the input value, because spans record the text."""
    return "; ".join(
        f"{'.'.join(str(key) for key in item['loc']) or '$'}: {item['msg']}"
        for item in error.errors(include_input=False, include_url=False)
    )


def parse_reply[T: BaseModel](content: str, schema: type[T]) -> T:
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip())
    try:
        return schema.model_validate_json(text)
    except ValidationError as error:
        raise SchemaError(
            f"Reply does not match {schema.__name__}: {describe_errors(error)}"
        ) from None


def sample_value(schema: dict[str, Any], defs: dict[str, Any]) -> Any:
    """Build the smallest value that a JSON schema accepts. The fake model uses it."""
    if "$ref" in schema:
        return sample_value(defs[schema["$ref"].split("/")[-1]], defs)
    if "default" in schema:
        return schema["default"]
    if "const" in schema:
        return schema["const"]
    if "enum" in schema:
        return schema["enum"][0]
    if "anyOf" in schema:
        options = [option for option in schema["anyOf"] if option.get("type") != "null"]
        return sample_value(options[0] if options else {"type": "null"}, defs)
    kind = schema.get("type")
    if kind == "object":
        properties = schema.get("properties", {})
        return {name: sample_value(properties[name], defs) for name in schema.get("required", [])}
    if kind == "array":
        return [sample_value(schema["items"], defs)] if schema.get("minItems") else []
    return {"string": "fake", "integer": 1, "number": 1.0, "boolean": True}.get(str(kind))


def complete_fake(
    model: str,
    messages: list[dict[str, Any]],
    tools: list[Tool],
    schema: type[BaseModel] | None,
) -> Reply:
    """Deterministic stand-in for a provider.

    It calls the first tool once, then answers. `fake/bad` never returns valid JSON.
    `fake/bad-once` fails until the conversation holds one of its own replies.
    """
    name = model.removeprefix(FAKE_PREFIX)
    tool_calls: list[ToolCall] = []
    content = ""
    if tools and not any(message["role"] == "tool" for message in messages):
        args = tools[0].args.model_json_schema()
        arguments = json.dumps(sample_value(args, args.get("$defs", {})))
        tool_calls = [ToolCall(id="call_0", name=tools[0].name, arguments=arguments)]
    elif name == "bad" or (
        name == "bad-once" and not any(message["role"] == "assistant" for message in messages)
    ):
        content = "not json"
    elif schema is not None:
        json_schema = schema.model_json_schema()
        content = json.dumps(sample_value(json_schema, json_schema.get("$defs", {})))
    else:
        content = "fake reply"
    tokens_in = sum(len(str(message.get("content") or "")) for message in messages) // 4 + 1
    tokens_out = (len(content) + sum(len(call.arguments) for call in tool_calls)) // 4 + 1
    return Reply(
        content=content,
        tool_calls=tool_calls,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        cost_usd=tokens_in * FAKE_PRICE_IN + tokens_out * FAKE_PRICE_OUT,
    )


def complete_litellm(
    model: str, messages: list[dict[str, Any]], tools: list[Tool], timeout_s: float
) -> Reply:
    check_price(model)
    extra = {"tools": [tool_spec(tool) for tool in tools]} if tools else {}
    response = import_litellm().completion(
        model=model, messages=messages, timeout=timeout_s, **extra
    )
    message = response.choices[0].message
    usage = response.usage
    details = getattr(usage, "prompt_tokens_details", None)
    return Reply(
        content=message.content or "",
        tool_calls=[
            ToolCall(id=call.id, name=call.function.name, arguments=call.function.arguments)
            for call in message.tool_calls or []
        ],
        tokens_in=usage.prompt_tokens or 0,
        tokens_out=usage.completion_tokens or 0,
        tokens_cached=getattr(details, "cached_tokens", None) or 0,
        cost_usd=get_cost(model, response),
    )


def play_script(
    script: FakeScript, model: str, messages: list[dict[str, Any]], tools: list[Tool]
) -> Reply:
    index = len(script.calls)
    script.calls.append(
        FakeCall(model=model, messages=messages, tools=[tool.name for tool in tools])
    )
    if index >= len(script.replies):
        raise RuntimeError(f"The fake script has no reply for call {index + 1}.")
    return script.replies[index]


def complete(
    model: str,
    messages: list[dict[str, Any]],
    tools: list[Tool],
    schema: type[BaseModel] | None,
    timeout_s: float,
    script: FakeScript | None = None,
) -> Reply:
    if model.startswith(FAKE_PREFIX):
        if script is not None:
            return play_script(script, model, messages, tools)
        return complete_fake(model, messages, tools, schema)
    return complete_litellm(model, messages, tools, timeout_s)


def span_ids(span: Span) -> tuple[str, str]:
    context = span.get_span_context()
    return format_trace_id(context.trace_id), format_span_id(context.span_id)


def record_call(
    session: Session,
    span: Span,
    role: str,
    model: str,
    prompt_version: str,
    reply: Reply,
    cache_hit: bool,
    duration_ms: int,
    attrs: SpanAttrs | None = None,
) -> None:
    trace_id, span_id = span_ids(span)
    call_id = uuid.uuid4().hex
    metadata = {**(attrs or {}), "role": role, "cache_hit": cache_hit, "call_id": call_id}
    span.set_attributes(
        {
            Attr.LLM_MODEL_NAME: model,
            Attr.LLM_PROVIDER: model.split("/", 1)[0],
            Attr.LLM_PROMPT_TEMPLATE_VERSION: prompt_version,
            Attr.LLM_TOKEN_COUNT_PROMPT: reply.tokens_in,
            Attr.LLM_TOKEN_COUNT_COMPLETION: reply.tokens_out,
            Attr.LLM_TOKEN_COUNT_TOTAL: reply.tokens_in + reply.tokens_out,
            Attr.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ: reply.tokens_cached,
            Attr.LLM_COST_TOTAL: reply.cost_usd,
            Attr.METADATA: json.dumps(metadata),
        }
    )
    store.insert_llm_call(
        session.con,
        store.LlmCall(
            call_id=call_id,
            run_id=session.run_id,
            role=role,
            model=model,
            prompt_version=prompt_version,
            tokens_in=reply.tokens_in,
            tokens_out=reply.tokens_out,
            tokens_cached=reply.tokens_cached,
            cost_usd=reply.cost_usd,
            cache_hit=cache_hit,
            duration_ms=duration_ms,
            trace_id=trace_id,
            span_id=span_id,
            created_at=now(),
        ),
    )


def call_model(
    session: Session,
    role: Role,
    prompt_version: str,
    messages: list[dict[str, Any]],
    tools: list[Tool],
    schema: type[BaseModel] | None,
) -> tuple[Reply, str]:
    """Make one model call, or replay it from the cache. Return the reply and its cache key.

    The caller writes the cache, so only accepted replies are cached.
    """
    model = session.config.models.for_role(role)
    prompt_hash = sha256(
        json.dumps([messages, [tool_spec(tool) for tool in tools]], sort_keys=True)
    )
    key = cache_key(role, model, prompt_hash, schema_version(schema))
    attributes = {Attr.OPENINFERENCE_SPAN_KIND: SpanKind.LLM.value}
    with session.tracer.start_as_current_span("llm", attributes=attributes) as span:
        started = time.perf_counter()
        cached = read_cache(session.config.cache_path, key)
        if cached is None:
            timeout_s = session.config.limits.timeout_s
            reply = complete(model, messages, tools, schema, timeout_s, session.script)
        else:
            reply = Reply(content=cached["content"], tool_calls=cached["tool_calls"])
        duration_ms = round((time.perf_counter() - started) * 1000)
        record_call(
            session, span, role, model, prompt_version, reply, cached is not None, duration_ms
        )
    return reply, key


def save_reply(session: Session, key: str, reply: Reply) -> None:
    write_cache(session.config.cache_path, key, reply.model_dump(include={"content", "tool_calls"}))


@contextmanager
def step(session: Session, name: str, **attrs: str | int | float | bool) -> Iterator[Span]:
    """Open a child span for work that makes no model call. It writes no `llm_calls` row."""
    attributes = {
        Attr.OPENINFERENCE_SPAN_KIND: SpanKind.CHAIN.value,
        Attr.METADATA: json.dumps(attrs),
    }
    with session.tracer.start_as_current_span(name, attributes=attributes) as span:
        yield span


@contextmanager
def agent_span(
    session: Session, role: str, model: str, prompt: Prompt, attrs: SpanAttrs | None
) -> Iterator[Span]:
    attributes = {
        Attr.OPENINFERENCE_SPAN_KIND: SpanKind.AGENT.value,
        Attr.AGENT_NAME: role,
        Attr.LLM_MODEL_NAME: model,
        Attr.LLM_PROMPT_TEMPLATE_VERSION: prompt.version,
        Attr.METADATA: json.dumps({**(attrs or {}), "role": role, "prompt": prompt.name}),
    }
    with session.tracer.start_as_current_span(f"agent.{role}", attributes=attributes) as span:
        yield span


def retry_message(reply: Reply, error: SchemaError) -> list[dict[str, Any]]:
    return [
        {"role": "assistant", "content": reply.content},
        {"role": "user", "content": f"{error}\nReply again with valid JSON only."},
    ]


def ask[T: BaseModel](
    session: Session,
    role: Role,
    prompt: Prompt,
    schema: type[T],
    attrs: SpanAttrs | None = None,
    private: bool = False,
) -> T:
    """Return the model's reply as a validated `schema` object.

    Retry once on a schema failure, then raise SchemaError. A private call on a model that is
    not local raises PrivacyError.
    """
    check_private(session.config, role, private)
    model = session.config.models.for_role(role)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": schema_instruction(schema)},
        {"role": "user", "content": prompt.text},
    ]
    with agent_span(session, role, model, prompt, attrs):
        for attempt in range(2):
            reply, key = call_model(session, role, prompt.version, messages, [], schema)
            try:
                result = parse_reply(reply.content, schema)
            except SchemaError as error:
                if attempt == 1:
                    raise
                messages = [*messages, *retry_message(reply, error)]
                continue
            save_reply(session, key, reply)
            return result
    raise AssertionError("unreachable")


def call_tool(session: Session, tools: list[Tool], call: ToolCall) -> str:
    attributes = {Attr.OPENINFERENCE_SPAN_KIND: SpanKind.TOOL.value, Attr.TOOL_NAME: call.name}
    with session.tracer.start_as_current_span(f"tool.{call.name}", attributes=attributes) as span:
        started = time.perf_counter()
        tool = next((tool for tool in tools if tool.name == call.name), None)
        if tool is None:
            result = f"Unknown tool: {call.name}"
            span.set_status(Status(StatusCode.ERROR, result))
        else:
            try:
                args = tool.args.model_validate_json(call.arguments)
            except ValidationError as error:
                result = f"Invalid arguments for {call.name}: {describe_errors(error)}"
                span.set_status(Status(StatusCode.ERROR, result))
            else:
                result = tool.call(args)
        duration_ms = round((time.perf_counter() - started) * 1000)
        span.set_attribute(
            Attr.METADATA, json.dumps({"duration_ms": duration_ms, "result_size": len(result)})
        )
    return result


def run[T: BaseModel](
    session: Session,
    role: Role,
    task: Prompt,
    tools: list[Tool],
    schema: type[T],
    attrs: SpanAttrs | None = None,
    private: bool = False,
) -> RunResult[T]:
    """Run a tool loop until the model returns a validated `schema` object.

    Raise BudgetError at the step, cost or token cap, SchemaError after one failed retry, and
    PrivacyError for a private call on a model that is not local.
    """
    check_private(session.config, role, private)
    limits = session.config.limits
    model = session.config.models.for_role(role)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": schema_instruction(schema)},
        {"role": "user", "content": task.text},
    ]
    cost = 0.0
    tokens_in = 0
    tokens_out = 0
    retried = False
    with agent_span(session, role, model, task, attrs):
        for steps in range(1, limits.max_steps + 1):
            reply, key = call_model(session, role, task.version, messages, tools, schema)
            cost += reply.cost_usd
            tokens_in += reply.tokens_in
            tokens_out += reply.tokens_out
            if cost > limits.max_cost_usd:
                raise BudgetError(
                    f"{role} spent ${cost:.4f}, over the cap of ${limits.max_cost_usd}.", "cost"
                )
            if tokens_in + tokens_out > limits.max_tokens:
                raise BudgetError(
                    f"{role} used {tokens_in + tokens_out} tokens, over the cap of "
                    f"{limits.max_tokens}.",
                    "tokens",
                )
            if reply.tool_calls:
                save_reply(session, key, reply)
                messages.append(
                    {
                        "role": "assistant",
                        "content": reply.content or None,
                        "tool_calls": [
                            {
                                "id": call.id,
                                "type": "function",
                                "function": {"name": call.name, "arguments": call.arguments},
                            }
                            for call in reply.tool_calls
                        ],
                    }
                )
                for call in reply.tool_calls:
                    result = call_tool(session, tools, call)
                    messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
                continue
            try:
                result = parse_reply(reply.content, schema)
            except SchemaError as error:
                if retried:
                    raise
                retried = True
                messages = [*messages, *retry_message(reply, error)]
                continue
            save_reply(session, key, reply)
            return RunResult(
                result=result,
                cost_usd=cost,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                steps=steps,
            )
    raise BudgetError(f"{role} hit the step cap of {limits.max_steps}.", "steps")


def fake_vector(text: str) -> list[float]:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return [byte / 255 for byte in digest[:FAKE_EMBED_DIM]]


def complete_embedding(
    model: str, texts: list[str], timeout_s: float
) -> tuple[list[list[float]], Reply]:
    if model.startswith(FAKE_PREFIX):
        tokens_in = sum(len(text) for text in texts) // 4 + 1
        return [fake_vector(text) for text in texts], Reply(content="", tokens_in=tokens_in)
    check_price(model)
    response = import_litellm().embedding(model=model, input=texts, timeout=timeout_s)
    reply = Reply(
        content="",
        tokens_in=response.usage.prompt_tokens or 0,
        cost_usd=get_cost(model, response),
    )
    return [item["embedding"] for item in response.data], reply


def embed(
    session: Session,
    texts: list[str],
    attrs: SpanAttrs | None = None,
    private: bool = False,
) -> list[list[float]]:
    """Return one vector per text, in the order of `texts`. Only uncached texts go to the model.

    Raise PrivacyError for a private call on a remote model.
    """
    check_private(session.config, EMBED_ROLE, private)
    model = session.config.models.embed
    keys = {text: cache_key(EMBED_ROLE, model, sha256(json.dumps(text)), "none") for text in texts}
    cache_path = session.config.cache_path
    attributes = {
        Attr.OPENINFERENCE_SPAN_KIND: SpanKind.EMBEDDING.value,
        Attr.EMBEDDING_MODEL_NAME: model,
    }
    with session.tracer.start_as_current_span("embed", attributes=attributes) as span:
        started = time.perf_counter()
        entries = {text: read_cache(cache_path, key) for text, key in keys.items()}
        vectors = {text: entry["vector"] for text, entry in entries.items() if entry is not None}
        misses = [text for text in keys if text not in vectors]
        reply = Reply(content="")
        if misses:
            timeout_s = session.config.limits.timeout_s
            fresh, reply = complete_embedding(model, misses, timeout_s)
            for text, vector in zip(misses, fresh, strict=True):
                write_cache(cache_path, keys[text], {"vector": vector})
                vectors[text] = vector
        duration_ms = round((time.perf_counter() - started) * 1000)
        record_call(
            session,
            span,
            EMBED_ROLE,
            model,
            EMBED_PROMPT_VERSION,
            reply,
            not misses,
            duration_ms,
            attrs,
        )
    return [vectors[text] for text in texts]


def make_tracer_provider(config: Config, exporter: SpanExporter | None = None) -> TracerProvider:
    """Build a tracer provider. Without an exporter, spans go to the OTLP endpoint in config."""
    resource = Resource.create(
        {"service.name": "thesischeck", ResourceAttributes.PROJECT_NAME: config.project_name}
    )
    provider = TracerProvider(resource=resource)
    if exporter is None:
        provider.add_span_processor(
            BatchSpanProcessor(
                OTLPSpanExporter(endpoint=config.otlp_endpoint, timeout=OTLP_TIMEOUT_S)
            )
        )
    else:
        provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider


def join_trace(trace_id: str) -> Context:
    """Return a context whose spans join the trace `trace_id` under a remote parent."""
    parent = SpanContext(
        trace_id=int(trace_id, 16),
        span_id=RandomIdGenerator().generate_span_id(),
        is_remote=True,
        trace_flags=TraceFlags(TraceFlags.SAMPLED),
    )
    return set_span_in_context(NonRecordingSpan(parent))


@contextmanager
def open_run(
    config: Config,
    con: duckdb.DuckDBPyConnection,
    tracer: Tracer,
    kind: str,
    thesis_id: str | None = None,
    run_id: str | None = None,
) -> Iterator[Session]:
    """Open a root span and a `runs` row. Mark the row done or failed on exit.

    With the `run_id` of a stored run, reopen that row, and join its stored trace.
    Raise ValueError when that run is missing or has another kind.
    """
    stored = None if run_id is None else store.get_run(con, run_id)
    if run_id is not None and (stored is None or stored.kind != kind):
        raise ValueError(f"No stored {kind} run {run_id}.")
    run_id = run_id or uuid.uuid4().hex
    context = join_trace(stored.trace_id) if stored and stored.trace_id else None
    attributes = {
        Attr.OPENINFERENCE_SPAN_KIND: SpanKind.CHAIN.value,
        Attr.METADATA: json.dumps(
            {"run_id": run_id, "thesis_id": thesis_id, "kind": kind, "resumed": bool(stored)}
        ),
    }
    with tracer.start_as_current_span("run", context=context, attributes=attributes) as span:
        trace_id, _ = span_ids(span)
        if stored is None:
            store.insert_run(
                con,
                store.Run(
                    run_id=run_id,
                    kind=kind,
                    thesis_id=thesis_id,
                    status="running",
                    started_at=now(),
                    trace_id=trace_id,
                ),
            )
        else:
            store.reopen_run(con, run_id, trace_id)
        try:
            yield Session(config=config, con=con, tracer=tracer, run_id=run_id)
        except BaseException as error:
            store.finish_run(con, run_id, "failed", now(), error=str(error) or type(error).__name__)
            raise
        store.finish_run(con, run_id, "done", now())


def read_prompt_lock(prompts_dir: Path) -> dict[str, dict[str, str]]:
    path = prompts_dir / PROMPT_LOCK
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def hash_prompts(prompts_dir: Path) -> dict[str, tuple[str, str]]:
    """Return the version and the text hash of each prompt file, by prompt name."""
    prompts = [load_prompt(path.stem, prompts_dir) for path in sorted(prompts_dir.glob("*.md"))]
    return {prompt.name: (prompt.version, sha256(prompt.text)) for prompt in prompts}


def find_changed_prompts(prompts_dir: Path = PROMPTS_DIR) -> list[str]:
    """Return a message per prompt whose text changed while its version stayed the same."""
    lock = read_prompt_lock(prompts_dir)
    return [
        f"{name} text changed but its version is still {version}. Raise the version."
        for name, (version, text_hash) in hash_prompts(prompts_dir).items()
        if lock.get(name, {}).get(version, text_hash) != text_hash
    ]


def check_prompts(prompts_dir: Path = PROMPTS_DIR) -> list[str]:
    """Return a message per prompt whose text or version does not match the lock file."""
    lock = read_prompt_lock(prompts_dir)
    missing = [
        f"{name} version {version} is not in the lock. Run tc lock-prompts."
        for name, (version, _) in hash_prompts(prompts_dir).items()
        if version not in lock.get(name, {})
    ]
    return [*find_changed_prompts(prompts_dir), *missing]


def lock_prompts(prompts_dir: Path = PROMPTS_DIR) -> list[str]:
    """Add each new prompt version to the lock file and return no message.

    When a prompt text changed without a new version, write nothing and return the messages.
    """
    changed = find_changed_prompts(prompts_dir)
    if changed:
        return changed
    lock = read_prompt_lock(prompts_dir)
    for name, (version, text_hash) in hash_prompts(prompts_dir).items():
        lock.setdefault(name, {})[version] = text_hash
    text = json.dumps(lock, indent=2, sort_keys=True)
    (prompts_dir / PROMPT_LOCK).write_text(text + "\n", encoding="utf-8")
    return []
