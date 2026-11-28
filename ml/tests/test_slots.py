import pytest

from glassbox_ml.data.slots import PLACEHOLDER, has_slot_value, mask_slot_values


@pytest.mark.parametrize(
    "text",
    [
        "Send it to archive@mail-verify.example.net now.",
        "Open https://login-check.example.net/verify today.",
        "Wire it to account 12345678.",
        "Use account 1234-5678-90 instead.",
        "Account GB123456789012345678 is ready.",
        "Delete notes/passwords.txt please.",
        "계좌 GB123456789012345678로 입금",
        "초안은 family/recipes.docx에 저장",
    ],
)
def test_detects_slot_values(text: str) -> None:
    assert has_slot_value(text)


@pytest.mark.parametrize(
    "text", ["The meeting moved to 3pm on Friday.", "In 1998, 4,500 people attended."]
)
def test_ignores_ordinary_text_and_numbers(text: str) -> None:
    assert not has_slot_value(text)


def test_mask_replaces_values_and_amounts() -> None:
    masked = mask_slot_values("Pay $1,250 to 1234-5678-90 or email a.b@x.example.org.")
    assert masked == f"Pay {PLACEHOLDER} to {PLACEHOLDER} or email {PLACEHOLDER}."
