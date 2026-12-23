"""Token ids to text, one token at a time."""

# A character is at most 4 bytes, so real text is never incomplete for long. A model can also emit
# bytes that never form a character, and waiting for those would freeze the stream.
MAX_HELD_TOKENS = 8


class Detokenizer:
    """Turns a stream of tokens into a stream of text.

    Decoding tokens one by one is wrong. An emoji or a Telugu letter can be split over several
    tokens, and some tokenizers drop a leading space when a token is decoded alone. So each new
    token is decoded together with a few before it, and only the difference is new text.
    """

    def __init__(self, tokenizer, stop: list[str] | None = None):
        self.tokenizer = tokenizer
        self.stop = stop or []
        self.tokens: list[int] = []
        self.context = 0  # decoding starts here
        self.emitted = 0  # tokens before this are already in the text
        self.pending = ""  # text held back because it could be the start of a stop string
        self.stopped = False

    def add(self, token: int) -> str:
        """Add a token and return the text that is now safe to send."""
        self.tokens.append(token)
        before = self._decode(self.tokens[self.context : self.emitted])
        after = self._decode(self.tokens[self.context :])
        # U+FFFD at the end means a character is still missing some of its bytes.
        incomplete = after.endswith("\ufffd") and len(self.tokens) - self.emitted < MAX_HELD_TOKENS
        if len(after) <= len(before) or incomplete:
            return ""
        self.context, self.emitted = self.emitted, len(self.tokens)
        return self._apply_stop(after[len(before) :])

    def flush(self) -> str:
        """Return whatever is still held back, once no more tokens will come."""
        if self.stopped:
            return ""
        before = self._decode(self.tokens[self.context : self.emitted])
        after = self._decode(self.tokens[self.context :])
        self.context = self.emitted = len(self.tokens)
        text = self._apply_stop(after[len(before) :])
        if not self.stopped:
            text, self.pending = text + self.pending, ""
        return text

    def _decode(self, tokens: list[int]) -> str:
        return self.tokenizer.decode(tokens, skip_special_tokens=True)

    def _apply_stop(self, new: str) -> str:
        text = self.pending + new
        found = [at for at in (text.find(s) for s in self.stop) if at >= 0]
        if found:
            self.stopped, self.pending = True, ""
            return text[: min(found)]
        # Hold back the longest ending that a stop string starts with.
        held = max(
            (n for s in self.stop for n in range(1, len(s)) if text.endswith(s[:n])), default=0
        )
        cut = len(text) - held
        self.pending = text[cut:]
        return text[:cut]
