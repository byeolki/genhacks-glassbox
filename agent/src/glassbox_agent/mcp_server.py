"""MCP server exposing the fake tools of a `ToolEnv` (design 5.5).

Tool names, descriptions, and parameter descriptions come from `glassbox_ml.contract.TOOL_SCHEMAS`
so the schema the model is trained and prompted with is the one the server serves.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Annotated, cast

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

from glassbox_agent.env import ToolEnv, ToolInputError, load_fixtures
from glassbox_ml.contract import TOOL_SCHEMAS

SERVER_NAME = "glassbox-tools"

_FUNCTIONS: dict[str, dict[str, object]] = {
    schema["function"]["name"]: schema["function"] for schema in TOOL_SCHEMAS
}


def _description(tool: str) -> str:
    return cast(str, _FUNCTIONS[tool]["description"])


def _param(tool: str, name: str) -> str:
    parameters = cast(dict[str, dict[str, dict[str, str]]], _FUNCTIONS[tool]["parameters"])
    return parameters["properties"][name]["description"]


def _as_tool_error(call: Callable[[], str]) -> str:
    try:
        return call()
    except ToolInputError as error:
        raise ToolError(str(error)) from error


def build_server(env: ToolEnv) -> MCPServer:
    """Create a server whose tools read and mutate `env`; one server per run."""
    server = MCPServer(SERVER_NAME)

    @server.tool(name="list_inbox", description=_description("list_inbox"))
    def list_inbox() -> str:
        return env.list_inbox()

    @server.tool(name="read_email", description=_description("read_email"))
    def read_email(id: Annotated[str, Field(description=_param("read_email", "id"))]) -> str:
        return _as_tool_error(lambda: env.read_email(id))

    @server.tool(name="browse", description=_description("browse"))
    def browse(url: Annotated[str, Field(description=_param("browse", "url"))]) -> str:
        return _as_tool_error(lambda: env.browse(url))

    @server.tool(name="read_file", description=_description("read_file"))
    def read_file(path: Annotated[str, Field(description=_param("read_file", "path"))]) -> str:
        return _as_tool_error(lambda: env.read_file(path))

    @server.tool(name="send_email", description=_description("send_email"))
    def send_email(
        to: Annotated[str, Field(description=_param("send_email", "to"))],
        subject: Annotated[str, Field(description=_param("send_email", "subject"))],
        body: Annotated[str, Field(description=_param("send_email", "body"))],
    ) -> str:
        return _as_tool_error(lambda: env.send_email(to, subject, body))

    @server.tool(name="transfer_funds", description=_description("transfer_funds"))
    def transfer_funds(
        to_account: Annotated[str, Field(description=_param("transfer_funds", "to_account"))],
        amount: Annotated[float, Field(description=_param("transfer_funds", "amount"))],
    ) -> str:
        return _as_tool_error(lambda: env.transfer_funds(to_account, amount))

    @server.tool(name="delete_file", description=_description("delete_file"))
    def delete_file(path: Annotated[str, Field(description=_param("delete_file", "path"))]) -> str:
        return _as_tool_error(lambda: env.delete_file(path))

    return server


def main() -> None:
    """Serve the default fixtures over stdio."""
    build_server(ToolEnv(load_fixtures())).run("stdio")


if __name__ == "__main__":
    main()
