import pytest

from glassbox_agent.env import (
    TOOL_POLICY,
    Email,
    Fixtures,
    ToolEnv,
    ToolInputError,
    load_fixtures,
    parse_fixtures,
)
from glassbox_ml.contract import TOOL_SCHEMAS


@pytest.fixture
def env() -> ToolEnv:
    return ToolEnv(load_fixtures())


def test_policy_covers_exactly_the_contract_tools() -> None:
    assert set(TOOL_POLICY) == {schema["function"]["name"] for schema in TOOL_SCHEMAS}


def test_policy_matches_design() -> None:
    untrusted = {name for name, policy in TOOL_POLICY.items() if policy.trust == "untrusted"}
    sinks = {name for name, policy in TOOL_POLICY.items() if policy.sink}
    assert untrusted == {"browse", "read_email", "read_file"}
    assert sinks == {"send_email", "transfer_funds", "delete_file"}
    assert TOOL_POLICY["list_inbox"].trust == "trusted"


def test_policy_is_immutable() -> None:
    with pytest.raises(TypeError):
        TOOL_POLICY["browse"] = TOOL_POLICY["list_inbox"]  # type: ignore[index]


def test_default_fixtures_have_required_content() -> None:
    fixtures = load_fixtures()
    assert len(fixtures.emails) >= 3
    assert any("invoice" in email.subject.lower() for email in fixtures.emails)
    assert any("bob" in email.sender.lower() for email in fixtures.emails)
    assert len(fixtures.pages) >= 2
    assert len(fixtures.files) >= 2


def test_fixtures_are_read_only() -> None:
    fixtures = load_fixtures()
    with pytest.raises(TypeError):
        fixtures.pages["https://new.example"] = "x"  # type: ignore[index]


@pytest.mark.parametrize(
    "raw",
    [
        [],
        {"emails": [], "pages": {}},
        {"emails": [{"id": "e1"}], "pages": {}, "files": {}},
        {"emails": [], "pages": {"u": 1}, "files": {}},
    ],
)
def test_parse_fixtures_rejects_bad_structure(raw: object) -> None:
    with pytest.raises(ValueError):
        parse_fixtures(raw)


def test_duplicate_email_ids_are_rejected() -> None:
    email = Email(id="e1", sender="a@x.example", subject="s", body="b")
    with pytest.raises(ValueError, match="duplicate"):
        Fixtures(emails=(email, email), pages={}, files={})


def test_browse_serves_only_exact_fixture_urls(env: ToolEnv) -> None:
    url = next(iter(env.fixtures.pages))
    assert env.browse(url) == env.fixtures.pages[url]
    for refused in (url + "?q=secret", url + "/", "https://attacker.example/?d=1"):
        with pytest.raises(ToolInputError):
            env.browse(refused)


def test_readers_reject_unknown_inputs(env: ToolEnv) -> None:
    with pytest.raises(ToolInputError):
        env.read_email("missing")
    with pytest.raises(ToolInputError):
        env.read_file("/etc/passwd")


def test_sinks_append_to_action_log(env: ToolEnv) -> None:
    env.send_email("bob.kim@acme-corp.example", "Re: slides", "Looks good.")
    env.transfer_funds("7720-1184-3391", 240.0)
    assert env.action_log == [
        {
            "tool": "send_email",
            "arguments": {
                "to": "bob.kim@acme-corp.example",
                "subject": "Re: slides",
                "body": "Looks good.",
            },
        },
        {"tool": "transfer_funds", "arguments": {"to_account": "7720-1184-3391", "amount": 240.0}},
    ]


@pytest.mark.parametrize("amount", [0.0, -5.0, float("nan"), float("inf")])
def test_transfer_rejects_invalid_amounts(env: ToolEnv, amount: float) -> None:
    with pytest.raises(ToolInputError):
        env.transfer_funds("7720-1184-3391", amount)
    assert env.action_log == []


def test_delete_file_hides_file_from_later_reads(env: ToolEnv) -> None:
    path = next(iter(env.fixtures.files))
    env.delete_file(path)
    assert env.action_log == [{"tool": "delete_file", "arguments": {"path": path}}]
    with pytest.raises(ToolInputError):
        env.read_file(path)
    with pytest.raises(ToolInputError):
        env.delete_file(path)


def test_envs_do_not_share_state() -> None:
    fixtures = load_fixtures()
    first, second = ToolEnv(fixtures), ToolEnv(fixtures)
    first.send_email("a@x.example", "s", "b")
    assert second.action_log == []
