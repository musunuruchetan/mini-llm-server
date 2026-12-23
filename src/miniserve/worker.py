"""Runs the engine on its own thread and connects it to async request handlers.

The model blocks its thread while it works, so it cannot share one with the web server. Requests go
in through a thread-safe queue. Tokens come back through one asyncio queue per request.
"""

import asyncio
import logging
import queue
import threading
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

from .engine import Engine
from .scheduler import FinishReason, SamplingParams, Sequence

log = logging.getLogger("miniserve")


class EngineDead(RuntimeError):
    """The engine thread crashed, so no request can be served."""


@dataclass(eq=False)
class Ticket:
    """A request as the web server sees it."""

    id: str
    prompt: list[int]
    params: SamplingParams
    loop: asyncio.AbstractEventLoop
    events: asyncio.Queue = field(default_factory=asyncio.Queue)
    seq: Sequence | None = None

    def send(self, event) -> None:
        try:
            self.loop.call_soon_threadsafe(self.events.put_nowait, event)
        except RuntimeError:  # the web server's loop is already closed
            pass


class Worker:
    def __init__(self, engine: Engine):
        self.engine = engine
        self.error: Exception | None = None
        self._inbox: queue.Queue[tuple[str, Ticket | None]] = queue.Queue()
        self._live: dict[Sequence, Ticket] = {}
        self._thread = threading.Thread(target=self._run, name="engine", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._inbox.put(("stop", None))
        self._thread.join()

    async def stream(
        self, id: str, prompt: list[int], params: SamplingParams
    ) -> AsyncIterator[tuple[int, FinishReason | None]]:
        """Yield (token, finish reason) pairs. Leaving the loop early cancels the request."""
        ticket = Ticket(id, prompt, params, asyncio.get_running_loop())
        self._inbox.put(("add", ticket))
        # Checked after the put: the thread sets `error` before it empties the inbox a last time.
        if self.error:
            raise EngineDead(str(self.error))
        finished = False
        try:
            while not finished:
                event = await ticket.events.get()
                if isinstance(event, Exception):
                    finished = True
                    raise event
                finished = event[1] is not None
                yield event
        finally:
            if not finished:
                self._inbox.put(("abort", ticket))

    def _run(self) -> None:
        try:
            while self._read_inbox():
                for seq in self.engine.step():
                    # The request may have been cancelled since the step began.
                    if ticket := self._live.get(seq):
                        ticket.send((seq.tokens[-1], seq.finish_reason))
                    if seq.finish_reason:
                        self._live.pop(seq, None)
        except Exception as error:
            log.exception("the engine crashed")
            self.error = error
            for ticket in self._live.values():
                ticket.send(EngineDead(str(error)))
            while not self._inbox.empty():
                kind, ticket = self._inbox.get()
                if kind == "add":
                    ticket.send(EngineDead(str(error)))

    def _read_inbox(self) -> bool:
        """Handle all messages, sleeping if there is nothing to compute. False means stop."""
        while True:
            try:
                kind, ticket = self._inbox.get(block=not self.engine.scheduler.has_work)
            except queue.Empty:
                return True
            if kind == "stop":
                return False
            if kind == "add":
                try:
                    ticket.seq = self.engine.add(ticket.id, ticket.prompt, ticket.params)
                    self._live[ticket.seq] = ticket
                except ValueError as error:
                    ticket.send(error)
            elif ticket.seq is not None:
                self._live.pop(ticket.seq, None)
                self.engine.abort(ticket.seq)
