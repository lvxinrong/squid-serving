from squid_serving.output import OutputProcessor, sse_event


class FakeTokenizer:
    def __init__(self, texts):
        self.texts = texts

    def decode(self, token_ids, **kwargs):
        assert kwargs["skip_special_tokens"] is True
        assert kwargs["clean_up_tokenization_spaces"] is False
        return self.texts[tuple(token_ids)]


def test_output_processor_emits_incremental_text():
    tokenizer = FakeTokenizer({
        (4,): " a",
        (4, 5): " a topic",
        (4, 5, 6): " a topic that",
    })
    processor = OutputProcessor(tokenizer)

    assert processor.process(4) == (
        b'data: {"token_id":4,"text":" a"}\n\n'
    )
    assert processor.process(5) == (
        b'data: {"token_id":5,"text":" topic"}\n\n'
    )
    assert processor.process(6) == (
        b'data: {"token_id":6,"text":" that"}\n\n'
    )


def test_output_processor_allows_empty_text_and_eos():
    tokenizer = FakeTokenizer({
        (4,): "",
        (4, 5): "你",
        (4, 5, 15): "你",
    })
    processor = OutputProcessor(tokenizer)

    assert processor.process(4) is None

    assert processor.process(5) == (
        'data: {"token_id":5,"text":"你"}\n\n'.encode("utf-8")
    )

    assert processor.process(15) is None


def test_done_event_uses_sse_framing():
    assert sse_event({
        "done": True,
        "finish_reason": "length",
    }) == (
        b'data: {"done":true,"finish_reason":"length"}\n\n'
    )
