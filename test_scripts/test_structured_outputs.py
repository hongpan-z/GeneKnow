"""
Tests for Structured Outputs, JSON parsing, and request hardening.
"""
import asyncio
import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from geneknow.llm import prompts


def make_response(payload):
    response = MagicMock()
    response.output_text = payload if isinstance(payload, str) else json.dumps(payload)
    response.usage = {"input_tokens": 10, "output_tokens": 5}
    return response


def make_client(payload):
    client = MagicMock()
    client.responses = MagicMock()
    client.responses.create = AsyncMock(return_value=make_response(payload))
    return client


def assert_strict_schema(schema, path="$"):
    if schema.get("type") == "object":
        assert schema.get("additionalProperties") is False, path
        properties = set(schema.get("properties", {}))
        required = set(schema.get("required", []))
        assert properties == required, path
        for name, child in schema.get("properties", {}).items():
            assert_strict_schema(child, f"{path}.{name}")
    elif schema.get("type") == "array":
        assert_strict_schema(schema["items"], f"{path}[]")


class TestParseJsonResponse:
    def test_plain_json(self):
        assert prompts._parse_json_response('{"a": 1}') == {"a": 1}
        assert prompts._parse_json_response("[1, 2]") == [1, 2]

    def test_fenced_json(self):
        assert prompts._parse_json_response('```json\n{"a": 1}\n```') == {"a": 1}

    def test_prose_wrapped_json(self):
        assert prompts._parse_json_response('Result: {"a": 1} done') == {"a": 1}
        assert prompts._parse_json_response("prefix [1, 2] suffix") == [1, 2]

    def test_empty_raises(self):
        with pytest.raises(json.JSONDecodeError):
            prompts._parse_json_response("")

    def test_invalid_raises(self):
        with pytest.raises(json.JSONDecodeError):
            prompts._parse_json_response("not json")


class TestStrictSchemas:
    def test_schemas_are_strict_root_objects(self):
        for name in ("CLAIM_SCHEMA", "VERI_SCHEMA", "CATEGORY_SCHEMA", "BRIEF_SCHEMA"):
            schema = getattr(prompts, name)
            assert schema["type"] == "object", name
            assert_strict_schema(schema, name)

    def test_wrapped_keys(self):
        assert "claims" in prompts.CLAIM_SCHEMA["properties"]
        assert "reports" in prompts.VERI_SCHEMA["properties"]
        assert "claims" in prompts.CATEGORY_SCHEMA["properties"]


class TestStructuredRequests:
    @pytest.mark.asyncio
    async def test_categorize_uses_structured_output(self):
        client = make_client({
            "claims": [{"id": 1, "claim": "Gene A regulates B", "category": "role"}]
        })

        result = await prompts.categorize_claims(
            [{"id": 1, "claim": "Gene A regulates B"}],
            client,
            asyncio.Semaphore(1),
            MagicMock(),
            asyncio.Lock(),
        )

        assert result == [
            {"id": 1, "claim": "Gene A regulates B", "category": "role"}
        ]
        kwargs = client.responses.create.call_args.kwargs
        assert kwargs["store"] is False
        assert kwargs["text"]["format"]["schema"] is prompts.CATEGORY_SCHEMA
        assert kwargs["text"]["format"]["strict"] is True

    @pytest.mark.asyncio
    async def test_brief_uses_structured_output(self):
        client = make_client({"type": "logical", "brief": "Gene A drives B."})
        params = {"g_insert": "GENE", "ct_insert": "CONTEXT", "client": client}

        result = await prompts.generate_brief_from_summary(
            "summary", params, MagicMock(), asyncio.Lock(), asyncio.Semaphore(1)
        )

        assert result == {"type": "logical", "brief": "Gene A drives B."}
        kwargs = client.responses.create.call_args.kwargs
        assert kwargs["store"] is False
        assert kwargs["text"]["format"]["schema"] is prompts.BRIEF_SCHEMA
        assert kwargs["text"]["format"]["strict"] is True

    @pytest.mark.asyncio
    async def test_plain_text_request_has_store_but_no_schema(self):
        client = make_client("plain summary")
        params = {"g_insert": "GENE", "ct_insert": "CONTEXT", "client": client}

        await prompts.summarize_passage(
            "passage", MagicMock(), params, asyncio.Lock(), asyncio.Semaphore(1)
        )

        kwargs = client.responses.create.call_args.kwargs
        assert kwargs["store"] is False
        assert "text" not in kwargs


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
