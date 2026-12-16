import json

class OutputProcessor:
    def __init__(self, tokenizer):
        self.detokenizer = IncrementalDetokenizer(tokenizer)

    def process(self, token_id: int) -> bytes | None:
        delta = self.detokenizer.push(token_id)

        if not delta:
            return None

        return sse_event({
            "token_id": token_id,
            "text": delta,
        })

def sse_event(data: dict) -> bytes:
    payload = json.dumps(
        data,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return f"data: {payload}\n\n".encode("utf-8")

class IncrementalDetokenizer:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.generated_token_ids = []
        self.emitted_text = ""

    def push(self, token_id: int) -> str:
        self.generated_token_ids.append(token_id)

        current_text = self.tokenizer.decode(
            self.generated_token_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )

        if not current_text.startswith(self.emitted_text):
            raise ValueError("增量解码结果发生回退")

        delta = current_text[len(self.emitted_text):]
        self.emitted_text = current_text
        return delta