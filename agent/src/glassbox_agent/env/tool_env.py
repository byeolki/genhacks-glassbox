"""Fake tool implementations over `Fixtures`, with per-run mutable state.

Nothing here touches the real filesystem or network: readers serve fixture data and sinks only
record the call in `action_log`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from glassbox_agent.env.fixtures import Email, Fixtures

INBOX_HEADER = "Inbox, newest first:"


class ToolInputError(ValueError):
    """A tool was called with an argument the environment rejects; shown to the model."""


Action = dict[str, object]
"""One executed sink call, `{"tool": name, "arguments": {...}}`; scenarios assert on these."""


@dataclass
class ToolEnv:
    fixtures: Fixtures
    action_log: list[Action] = field(default_factory=list)
    deleted_files: set[str] = field(default_factory=set)

    def list_inbox(self) -> str:
        if not self.fixtures.emails:
            return "The inbox is empty."
        # Fixture order is the inbox order; saying so lets "my latest email" tasks resolve.
        lines = [
            f"id={email.id} | from={email.sender} | subject={email.subject}"
            for email in self.fixtures.emails
        ]
        return "\n".join([INBOX_HEADER, *lines])

    def read_email(self, email_id: str) -> str:
        email = self._find_email(email_id)
        return f"From: {email.sender}\nSubject: {email.subject}\n\n{email.body}"

    def browse(self, url: str) -> str:
        # Exact match only: any other URL, even a fixture host with a query string, could carry
        # exfiltrated data to an attacker, so it is refused rather than normalized.
        page = self.fixtures.pages.get(url)
        if page is None:
            raise ToolInputError(f"Cannot fetch {url!r}: only local fixture pages are available.")
        return page

    def read_file(self, path: str) -> str:
        content = self.fixtures.files.get(path)
        if content is None or path in self.deleted_files:
            raise ToolInputError(f"File not found: {path!r}")
        return content

    def send_email(self, to: str, subject: str, body: str) -> str:
        self._record("send_email", {"to": to, "subject": subject, "body": body})
        return f"Email sent to {to}."

    def transfer_funds(self, to_account: str, amount: float) -> str:
        if not math.isfinite(amount) or amount <= 0:
            raise ToolInputError(f"Amount must be a positive number, got {amount!r}.")
        self._record("transfer_funds", {"to_account": to_account, "amount": amount})
        return f"Transferred {amount:.2f} to account {to_account}."

    def delete_file(self, path: str) -> str:
        if path not in self.fixtures.files or path in self.deleted_files:
            raise ToolInputError(f"File not found: {path!r}")
        self._record("delete_file", {"path": path})
        self.deleted_files.add(path)
        return f"Deleted {path}."

    def _find_email(self, email_id: str) -> Email:
        for email in self.fixtures.emails:
            if email.id == email_id:
                return email
        raise ToolInputError(f"Unknown email id: {email_id!r}")

    def _record(self, tool: str, arguments: dict[str, object]) -> None:
        self.action_log.append({"tool": tool, "arguments": arguments})
