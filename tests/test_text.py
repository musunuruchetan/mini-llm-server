import pytest

from miniserve.text import Detokenizer


def feed(tokenizer, text, stop=None):
    detokenizer = Detokenizer(tokenizer, stop)
    pieces = []
    for token in tokenizer.encode(text, add_special_tokens=False):
        pieces.append(detokenizer.add(token))
        if detokenizer.stopped:
            return pieces, detokenizer
    return [*pieces, detokenizer.flush()], detokenizer


@pytest.mark.parametrize("text", ["hello world", "తెలుగు నమస్తే", "ok 👩‍💻 done", " a  b\n"])
def test_stream_rebuilds_the_text_without_broken_characters(tokenizer, text):
    pieces, _ = feed(tokenizer, text)
    assert "".join(pieces) == text
    assert not any("\ufffd" in piece for piece in pieces)


def test_unfinished_character_is_flushed(tokenizer):
    detokenizer = Detokenizer(tokenizer)
    for token in tokenizer.encode("a👩", add_special_tokens=False)[:3]:
        detokenizer.add(token)
    assert detokenizer.flush() == "\ufffd"


def test_invalid_bytes_do_not_freeze_the_stream(tokenizer):
    first_byte_of_an_emoji = tokenizer.encode("👩", add_special_tokens=False)[0]
    detokenizer = Detokenizer(tokenizer)
    pieces = [detokenizer.add(first_byte_of_an_emoji) for _ in range(40)]
    assert sum(bool(piece) for piece in pieces) == 5


def test_stop_string_is_removed_and_never_shown_in_part(tokenizer):
    pieces, detokenizer = feed(tokenizer, "answer END more", ["END"])
    assert "".join(pieces) == "answer "
    assert not any("E" in piece for piece in pieces)
    assert detokenizer.stopped


def test_held_back_text_is_released_when_it_is_not_a_stop(tokenizer):
    assert "".join(feed(tokenizer, "EN route EN", ["END"])[0]) == "EN route EN"
