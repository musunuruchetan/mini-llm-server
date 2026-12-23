"""The OpenAI-style HTTP API."""

import json
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Any, Literal

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from .engine import Engine
from .scheduler import SamplingParams
from .text import Detokenizer
from .worker import EngineDead, Worker


class StreamOptions(BaseModel):
    include_usage: bool = False


class GenerationRequest(BaseModel):
    # Unknown fields are refused. Ignoring them would return output the caller did not ask for.
    model_config = ConfigDict(extra="forbid")

    model: str
    stream: bool = False
    stream_options: StreamOptions | None = None
    temperature: Annotated[float, Field(ge=0, le=2)] | None = 1.0
    top_p: Annotated[float, Field(gt=0, le=1)] | None = 1.0
    top_k: Annotated[int, Field(ge=-1)] | None = 0
    seed: int | None = None
    stop: str | list[str] | None = None
    ignore_eos: bool = False
    user: str | None = None
    # Accepted only at the value that means "off", because clients send them by default.
    n: Literal[1] | None = 1
    frequency_penalty: Literal[0] | None = 0
    presence_penalty: Literal[0] | None = 0
    repetition_penalty: Literal[1] | None = 1

    def sampling(self, max_tokens: int) -> SamplingParams:
        return SamplingParams(
            max_tokens=max_tokens,
            temperature=1.0 if self.temperature is None else self.temperature,
            top_p=self.top_p or 1.0,
            top_k=max(self.top_k or 0, 0),
            seed=self.seed,
            ignore_eos=self.ignore_eos,
        )

    def stops(self) -> list[str]:
        stops = [self.stop] if isinstance(self.stop, str) else self.stop or []
        return [s for s in stops if s]


class CompletionRequest(GenerationRequest):
    prompt: str | list[int]
    max_tokens: Annotated[int, Field(ge=1)] | None = 16
    logprobs: None = None


class Message(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: Literal["system", "user", "assistant"]
    content: str


class ChatRequest(GenerationRequest):
    messages: Annotated[list[Message], Field(min_length=1)]
    max_tokens: Annotated[int, Field(ge=1)] | None = None
    max_completion_tokens: Annotated[int, Field(ge=1)] | None = None
    logprobs: Literal[False] | None = False
    chat_template_kwargs: dict[str, Any] = {}


class ApiError(Exception):
    def __init__(self, status: int, message: str, kind: str = "invalid_request_error"):
        self.status, self.message, self.kind = status, message, kind


def error_response(status: int, message: str, kind: str = "invalid_request_error"):
    body = {"error": {"message": message, "type": kind, "param": None, "code": None}}
    return JSONResponse(body, status_code=status)


def create_app(engine: Engine, tokenizer, model_name: str) -> FastAPI:
    worker = Worker(engine)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        worker.start()
        yield
        worker.stop()

    app = FastAPI(title="mini-llm-server", lifespan=lifespan)

    @app.exception_handler(ApiError)
    async def on_api_error(_: Request, e: ApiError):
        return error_response(e.status, e.message, e.kind)

    @app.exception_handler(EngineDead)
    async def on_engine_dead(_: Request, e: EngineDead):
        return error_response(503, f"the engine has crashed: {e}", "server_error")

    @app.exception_handler(RequestValidationError)
    async def on_invalid(_: Request, e: RequestValidationError):
        first = e.errors()[0]
        where = ".".join(str(part) for part in first["loc"][1:])
        return error_response(400, f"{where}: {first['msg']}" if where else first["msg"])

    @app.get("/health")
    async def health():
        if worker.error:
            raise EngineDead(str(worker.error))
        return {"status": "ok"}

    @app.get("/v1/models")
    async def models():
        card = {"id": model_name, "object": "model", "created": 0, "owned_by": "miniserve"}
        return {"object": "list", "data": [card | {"max_model_len": engine.max_request_tokens}]}

    @app.get("/metrics", response_class=PlainTextResponse)
    async def metrics():
        stats, sched = engine.stats, engine.scheduler
        rows = [
            ("requests_running", "gauge", len(sched.running)),
            ("requests_waiting", "gauge", len(sched.waiting)),
            ("kv_cache_usage_ratio", "gauge", engine.blocks.usage),
            ("requests_total", "counter", stats.requests),
            ("prompt_tokens_total", "counter", stats.prompt_tokens),
            ("prompt_tokens_cached_total", "counter", sched.cached_tokens),
            ("output_tokens_total", "counter", stats.output_tokens),
            ("preemptions_total", "counter", sched.preemptions),
            ("engine_steps_total", "counter", stats.steps),
            ("engine_busy_seconds_total", "counter", stats.busy_seconds),
        ]
        return "".join(
            f"# TYPE miniserve_{name} {kind}\nminiserve_{name} {value}\n"
            for name, kind, value in rows
        )

    @app.post("/v1/completions")
    async def completions(body: CompletionRequest):
        check_model(body.model)
        if isinstance(body.prompt, str):
            prompt = tokenizer.encode(body.prompt)
        else:
            prompt = body.prompt
        return await respond(body, prompt, body.max_tokens or 16, chat=False)

    @app.post("/v1/chat/completions")
    async def chat_completions(body: ChatRequest):
        check_model(body.model)
        try:
            text = tokenizer.apply_chat_template(
                [m.model_dump() for m in body.messages],
                **body.chat_template_kwargs,
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception as e:  # templates raise their own errors, for example on role order
            raise ApiError(400, f"the chat template refused these messages: {e}") from e
        prompt = tokenizer.encode(text, add_special_tokens=False)
        room = max(engine.max_request_tokens - len(prompt), 1)
        limit = body.max_completion_tokens or body.max_tokens or room
        return await respond(body, prompt, limit, chat=True)

    def check_model(name: str) -> None:
        if name != model_name:
            raise ApiError(404, f"model {name!r} is not loaded; this server has {model_name!r}")

    async def respond(body: GenerationRequest, prompt: list[int], max_tokens: int, chat: bool):
        params = body.sampling(max_tokens)
        try:
            engine.check(prompt, params)  # reads settings only, so any thread may call it
        except ValueError as e:
            raise ApiError(400, str(e)) from e
        if worker.error:
            raise EngineDead(str(worker.error))

        id = ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex
        parts = generate(id, prompt, params, body.stops())
        base = {"id": id, "created": int(time.time()), "model": model_name}
        if body.stream:
            usage = bool(body.stream_options and body.stream_options.include_usage)
            events = stream_events(parts, base, len(prompt), chat, usage)
            return StreamingResponse(events, media_type="text/event-stream")

        text, reason, count = "", None, 0
        async for piece, reason, count in parts:  # noqa: B007 (the last values are used below)
            text += piece
        choice = {"index": 0, "logprobs": None, "finish_reason": reason}
        if chat:
            choice["message"] = {"role": "assistant", "content": text}
        else:
            choice["text"] = text
        return base | {
            "object": "chat.completion" if chat else "text_completion",
            "choices": [choice],
            "usage": usage_of(len(prompt), count),
        }

    async def generate(
        id: str, prompt: list[int], params: SamplingParams, stop: list[str]
    ) -> AsyncIterator[tuple[str, str | None, int]]:
        """Yield (new text, finish reason, tokens so far)."""
        detokenizer = Detokenizer(tokenizer, stop)
        count = 0
        stream = worker.stream(id, prompt, params)
        try:
            async for token, reason in stream:
                count += 1
                text = detokenizer.add(token)
                if reason and not detokenizer.stopped:
                    text += detokenizer.flush()
                if detokenizer.stopped:
                    yield text, "stop", count
                    return
                yield text, reason.value if reason else None, count
        finally:
            await stream.aclose()  # cancels the request in the engine if it is still running

    async def stream_events(parts, base: dict, prompt_tokens: int, chat: bool, usage: bool):
        base = base | {"object": "chat.completion.chunk" if chat else "text_completion"}

        def event(choices: list[dict], **extra) -> str:
            return (
                f"data: {json.dumps(base | {'choices': choices} | extra, ensure_ascii=False)}\n\n"
            )

        def choice(text: str, reason: str | None, **delta) -> dict:
            content = {"delta": delta | {"content": text}} if chat else {"text": text}
            return {"index": 0, "logprobs": None, "finish_reason": reason} | content

        count = 0
        try:
            if chat:
                yield event([choice("", None, role="assistant")])
            async for text, reason, count in parts:  # noqa: B007
                if text or reason:
                    yield event([choice(text, reason)])
            if usage:
                yield event([], usage=usage_of(prompt_tokens, count))
        except EngineDead as e:
            # The 200 status is already sent, so the error has to travel inside the stream.
            yield f"data: {json.dumps({'error': {'message': str(e), 'type': 'server_error'}})}\n\n"
        finally:
            await parts.aclose()
        yield "data: [DONE]\n\n"

    def usage_of(prompt_tokens: int, output_tokens: int) -> dict:
        return {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": output_tokens,
            "total_tokens": prompt_tokens + output_tokens,
        }

    return app
