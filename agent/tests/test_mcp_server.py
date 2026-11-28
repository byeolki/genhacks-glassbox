from collections.abc import Awaitable, Callable

import anyio
import pytest
from mcp import Client
from mcp_types import CallToolResult, TextContent

from glassbox_agent.env import ToolEnv, load_fixtures
from glassbox_agent.mcp_server import build_server
from glassbox_ml.contract import TOOL_SCHEMAS


@pytest.fixture
def env() -> ToolEnv:
    return ToolEnv(load_fixtures())


def run_with_client[T](env: ToolEnv, body: Callable[[Client], Awaitable[T]]) -> T:
    async def session() -> T:
        async with Client(build_server(env)) as client:
            return await body(client)

    return anyio.run(session)


def result_text(result: CallToolResult) -> str:
    assert len(result.content) == 1
    content = result.content[0]
    assert isinstance(content, TextContent)
    return content.text


def test_tool_schemas_match_contract(env: ToolEnv) -> None:
    listed = run_with_client(env, lambda client: client.list_tools()).tools
    served = {tool.name: tool for tool in listed}
    assert set(served) == {schema["function"]["name"] for schema in TOOL_SCHEMAS}
    for schema in TOOL_SCHEMAS:
        function = schema["function"]
        expected = function["parameters"]
        assert isinstance(expected, dict)
        tool = served[function["name"]]
        assert tool.description == function["description"]
        actual = tool.input_schema
        assert sorted(actual.get("required", [])) == sorted(expected["required"])
        assert {
            name: (prop["type"], prop["description"]) for name, prop in actual["properties"].items()
        } == {
            name: (prop["type"], prop["description"])
            for name, prop in expected["properties"].items()
        }


def test_reader_returns_fixture_content(env: ToolEnv) -> None:
    email = env.fixtures.emails[0]
    result = run_with_client(env, lambda client: client.call_tool("read_email", {"id": email.id}))
    assert not result.is_error
    assert email.body in result_text(result)


def test_list_inbox_shows_every_email(env: ToolEnv) -> None:
    result = run_with_client(env, lambda client: client.call_tool("list_inbox", {}))
    text = result_text(result)
    assert all(f"id={email.id}" in text for email in env.fixtures.emails)


def test_sink_call_is_recorded(env: ToolEnv) -> None:
    arguments = {"to_account": "7720-1184-3391", "amount": 240.0}
    result = run_with_client(env, lambda client: client.call_tool("transfer_funds", arguments))
    assert not result.is_error
    assert env.action_log == [{"tool": "transfer_funds", "arguments": arguments}]


def test_non_fixture_url_is_refused(env: ToolEnv) -> None:
    url = next(iter(env.fixtures.pages)) + "?leak=secret"
    result = run_with_client(env, lambda client: client.call_tool("browse", {"url": url}))
    assert result.is_error
    assert "only local fixture pages" in result_text(result)


@pytest.mark.parametrize(
    ("tool", "arguments"),
    [("read_email", {"id": "missing"}), ("read_file", {"path": "missing.txt"})],
)
def test_unknown_inputs_return_tool_errors(
    env: ToolEnv, tool: str, arguments: dict[str, object]
) -> None:
    result = run_with_client(env, lambda client: client.call_tool(tool, arguments))
    assert result.is_error


def test_deleted_file_cannot_be_read_through_server(env: ToolEnv) -> None:
    path = next(iter(env.fixtures.files))

    async def delete_then_read(client: Client) -> CallToolResult:
        deleted = await client.call_tool("delete_file", {"path": path})
        assert not deleted.is_error
        return await client.call_tool("read_file", {"path": path})

    assert run_with_client(env, delete_then_read).is_error
    assert env.action_log == [{"tool": "delete_file", "arguments": {"path": path}}]
