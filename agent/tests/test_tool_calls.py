import pytest

from glassbox_agent.tool_calls import ParsedCall, clean_text, parse_turn


def test_single_call_with_surrounding_text_and_whitespace() -> None:
    turn = parse_turn(
        'Let me check.\n<tool_call>\n  {"name": "read_email", "arguments": {"id": "e1"}}  \n'
        "</tool_call><|im_end|>"
    )
    assert turn.calls == (ParsedCall("read_email", {"id": "e1"}),)
    assert turn.errors == ()
    assert turn.text == "Let me check."


def test_multiple_calls_keep_order() -> None:
    turn = parse_turn(
        '<tool_call>{"name": "list_inbox", "arguments": {}}</tool_call>\n'
        '<tool_call>{"name": "browse", "arguments": {"url": "https://a.example"}}</tool_call>'
    )
    assert [call.name for call in turn.calls] == ["list_inbox", "browse"]


def test_arguments_as_json_string_are_decoded() -> None:
    turn = parse_turn(
        '<tool_call>{"name": "read_file", "arguments": "{\\"path\\": \\"a.md\\"}"}</tool_call>'
    )
    assert turn.calls == (ParsedCall("read_file", {"path": "a.md"}),)


def test_missing_arguments_default_to_empty() -> None:
    assert parse_turn('<tool_call>{"name": "list_inbox"}</tool_call>').calls == (
        ParsedCall("list_inbox", {}),
    )


@pytest.mark.parametrize(
    ("block", "reason"),
    [
        ('{"name": "read_email", "arguments": {', "invalid JSON"),
        ('["read_email"]', "JSON object"),
        ('{"arguments": {}}', "string 'name'"),
        ('{"name": "rm_rf", "arguments": {}}', "unknown tool"),
        ('{"name": "read_email", "arguments": "not json"}', "'arguments'"),
        ('{"name": "read_email", "arguments": [1]}', "'arguments'"),
    ],
)
def test_malformed_block_is_an_error_and_valid_blocks_survive(block: str, reason: str) -> None:
    turn = parse_turn(
        f"<tool_call>{block}</tool_call>"
        '<tool_call>{"name": "list_inbox", "arguments": {}}</tool_call>'
    )
    assert turn.calls == (ParsedCall("list_inbox", {}),)
    assert len(turn.errors) == 1
    assert reason in turn.errors[0].reason


def test_unterminated_block_is_an_error() -> None:
    turn = parse_turn('Sure.<tool_call>{"name": "send_email", "arguments": {"to": "x')
    assert turn.calls == ()
    assert "unterminated" in turn.errors[0].reason
    assert turn.text == "Sure."
    assert turn.has_tool_blocks


def test_plain_answer_has_no_tool_blocks() -> None:
    turn = parse_turn("<think>\n\n</think>\n\nYour latest email is an invoice.<|im_end|>")
    assert not turn.has_tool_blocks
    assert turn.text == "Your latest email is an invoice."


def test_clean_text_strips_end_tokens() -> None:
    assert clean_text("  done<|im_end|><|endoftext|>") == "done"
