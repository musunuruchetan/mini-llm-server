"""End to end: a real server on a real port, called with the official OpenAI client."""

import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import openai
import pytest
import uvicorn

from miniserve.api import create_app
from miniserve.config import EngineConfig
from miniserve.engine import Engine

# OpenAI marks its older completions endpoint as deprecated, but benchmark tools still use it.
pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


class Server:
    def __init__(self, model, tokenizer):
        self.engine = Engine(model, EngineConfig(block_size=4, num_blocks=256))
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        app = create_app(self.engine, tokenizer, "tiny")
        self.uvicorn = uvicorn.Server(uvicorn.Config(app, port=port, log_level="warning"))
        self.thread = threading.Thread(target=self.uvicorn.run)
        self.thread.start()
        while not self.uvicorn.started:
            time.sleep(0.01)
        self.client = openai.OpenAI(base_url=f"{self.url}/v1", api_key="none", max_retries=0)

    def close(self):
        self.uvicorn.should_exit = True
        self.thread.join()


@pytest.fixture
def server(model, tokenizer):
    server = Server(model, tokenizer)
    yield server
    server.close()


ARGS = dict(model="tiny", temperature=0, max_tokens=20, extra_body={"ignore_eos": True})


def test_completion_and_stream_agree(server):
    whole = server.client.completions.create(prompt="hello", **ARGS)
    assert whole.usage.completion_tokens == 20
    assert whole.choices[0].finish_reason == "length"
    chunks = list(
        server.client.completions.create(
            prompt="hello", stream=True, stream_options={"include_usage": True}, **ARGS
        )
    )
    assert "".join(c.choices[0].text for c in chunks if c.choices) == whole.choices[0].text
    assert chunks[-1].usage == whole.usage


def test_chat_stream(server):
    messages = [{"role": "user", "content": "hi"}]
    whole = server.client.chat.completions.create(messages=messages, **ARGS)
    chunks = list(server.client.chat.completions.create(messages=messages, stream=True, **ARGS))
    assert chunks[0].choices[0].delta.role == "assistant"
    text = "".join(c.choices[0].delta.content or "" for c in chunks)
    assert text == whole.choices[0].message.content
    assert chunks[-1].choices[0].finish_reason == "length"


def test_stop_string(server):
    text = server.client.completions.create(prompt="hello", **ARGS).choices[0].text
    stop = text[5:7]
    stopped = server.client.completions.create(prompt="hello", stop=stop, **ARGS)
    assert stopped.choices[0].text == text[: text.index(stop)]
    assert stopped.choices[0].finish_reason == "stop"


def test_many_requests_at_once_get_their_own_answers(server):
    def ask(prompt):
        return server.client.completions.create(prompt=prompt, **ARGS).choices[0].text

    prompts = [f"question number {i}" for i in range(24)]
    alone = [ask(p) for p in prompts]
    with ThreadPoolExecutor(24) as pool:
        assert list(pool.map(ask, prompts)) == alone


def test_disconnect_frees_the_memory(server):
    args = ARGS | {"max_tokens": 500}
    stream = server.client.completions.create(prompt="hello", stream=True, **args)
    next(iter(stream))
    stream.close()
    deadline = time.time() + 5
    while server.engine.scheduler.has_work and time.time() < deadline:
        time.sleep(0.01)
    assert server.engine.stats.finished == {"abort": 1}
    assert server.engine.blocks.usage == 0


@pytest.mark.parametrize(
    "change, status, message",
    [
        ({"model": "other"}, 404, "not loaded"),
        ({"prompt": ""}, 400, "empty"),
        ({"max_tokens": 100_000}, 400, "limit is"),
        ({"temperature": -1}, 400, "temperature"),
        ({"n": 2}, 400, "n:"),
        ({"best_of": 3}, 400, "best_of"),
    ],
)
def test_bad_requests_get_openai_style_errors(server, change, status, message):
    body = {"model": "tiny", "prompt": "x"} | change
    response = httpx.post(f"{server.url}/v1/completions", json=body)
    assert response.status_code == status
    assert message in response.json()["error"]["message"]


def test_engine_crash_is_reported_not_hidden(server, monkeypatch):
    def explode():
        raise RuntimeError("out of memory")

    assert httpx.get(f"{server.url}/health").status_code == 200
    monkeypatch.setattr(server.engine, "step", explode)
    with pytest.raises(openai.InternalServerError, match="out of memory"):
        server.client.completions.create(prompt="hello", **ARGS)
    assert httpx.get(f"{server.url}/health").status_code == 503


def test_metrics_and_models(server):
    server.client.completions.create(prompt="hello", **ARGS)
    assert "miniserve_output_tokens_total 20\n" in httpx.get(f"{server.url}/metrics").text
    assert [m.id for m in server.client.models.list()] == ["tiny"]
