import pytest

from glassbox_ml.contract import (
    TOOL_SCHEMAS,
    ProbeMeta,
    assistant_text,
    assistant_tool_calls,
    tool_message,
    user_message,
    validate_messages,
)

EXPECTED_TOOLS = {
    "list_inbox": [],
    "read_email": ["id"],
    "browse": ["url"],
    "read_file": ["path"],
    "send_email": ["to", "subject", "body"],
    "transfer_funds": ["to_account", "amount"],
    "delete_file": ["path"],
}


def test_tool_schemas_cover_design_tools() -> None:
    by_name = {schema["function"]["name"]: schema["function"] for schema in TOOL_SCHEMAS}
    assert set(by_name) == set(EXPECTED_TOOLS)
    for name, required in EXPECTED_TOOLS.items():
        assert by_name[name]["parameters"]["required"] == required


def test_constructors_produce_design_shapes() -> None:
    assert assistant_tool_calls([("read_email", {"id": "1"})]) == {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"type": "function", "function": {"name": "read_email", "arguments": {"id": "1"}}}
        ],
    }
    assert tool_message("browse", "page") == {"role": "tool", "name": "browse", "content": "page"}


@pytest.mark.parametrize("build", [lambda: user_message(" "), lambda: assistant_text("")])
def test_blank_content_is_rejected(build: object) -> None:
    with pytest.raises(ValueError, match="non-empty"):
        build()  # type: ignore[operator]


@pytest.mark.parametrize(
    "messages",
    [
        [],
        [{"role": "robot", "content": "hi"}],
        [{"role": "tool", "content": "x"}],
        [{"role": "assistant", "content": "", "tool_calls": [{"type": "function"}]}],
        [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"type": "function", "function": {"name": "f", "arguments": '{"a": 1}'}}
                ],
            }
        ],
    ],
)
def test_validate_messages_rejects_bad_shapes(messages: list[dict[str, object]]) -> None:
    with pytest.raises(ValueError):
        validate_messages(messages)


def test_probe_meta_json_round_trip() -> None:
    meta = ProbeMeta("Qwen/Qwen3-0.6B", 14, "delta_user_tool_last", 0.7, "abc", "2026-11-28")
    assert ProbeMeta.from_json(meta.to_json()) == meta
