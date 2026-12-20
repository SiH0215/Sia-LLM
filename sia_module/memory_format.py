"""Validate Gemma output before Mem0 can treat malformed JSON as an empty result."""
import json
import re


class MemoryFormatError(ValueError):
    pass


def response_format(key, properties):
    item = {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}
    schema = {"type": "object", "properties": {key: {"type": "array", "items": item}},
              "required": [key], "additionalProperties": False}
    return {"type": "json_schema", "json_schema": {"name": key, "strict": True, "schema": schema}}


MEMORY = response_format("memory", {"text": {"type": "string"}})
DUPLICATES = response_format("duplicates", {
    "draft": {"type": "integer"}, "matching_memory": {"type": "string"},
})


def normalize(value):
    if isinstance(value, dict):
        keys = value.keys() & {"memory", "memories", "facts"}
        if len(keys) != 1:
            raise ValueError("missing or ambiguous memory field")
        value = value[keys.pop()]
    if isinstance(value, (str, dict)):
        value = [value]
    if not isinstance(value, list) or len(value) > 5:
        raise ValueError("invalid memory list")
    result = []
    for item in value:
        if isinstance(item, dict):
            item = item.get("text", item.get("memory"))
        if not isinstance(item, str) or not item.strip():
            raise ValueError("invalid memory entry")
        result.append({"text": item.strip()})
    return result


def structured(generate, messages, schema, validate, **options):
    options["response_format"] = schema
    for attempt in range(2):
        try:
            raw = generate(messages=messages, **options)
        except Exception as error:
            # Some local OpenAI-compatible servers accept only JSON object mode.
            if attempt or getattr(error, "status_code", None) != 400 or not any(
                word in str(error).lower() for word in ("schema", "response_format", "grammar")
            ):
                raise
            options["response_format"] = {"type": "json_object"}
            continue
        try:
            if not isinstance(raw, str):
                raise ValueError("missing JSON")
            raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.I)
            return validate(json.loads(raw, strict=False))
        except ValueError as error:
            if attempt:
                raise MemoryFormatError("장기기억 JSON 검증 실패") from error
            hint = ("기억은 핵심만 3개 이내로, 각 text는 짧은 문자열로 작성해."
                    if schema is MEMORY else "입력에 실제로 있는 번호와 ID만 사용해.")
            messages = [{**messages[0], "content": messages[0]["content"] +
                         "\n형식을 다시 확인해. " + hint + " JSON 객체만 출력해."}, *messages[1:]]
