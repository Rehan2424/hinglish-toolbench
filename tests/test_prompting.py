import pytest

from htb.prompting import calendar_line, render_system
from htb.schema import Context

CTX = Context(now="2027-01-30T13:40", city="Jaipur")  # a Saturday


def test_v1_is_the_default_and_has_no_calendar():
    text = render_system(CTX)
    assert text == render_system(CTX, version="v1")
    assert "Calendar:" not in text and "7. Spoken numbers" not in text
    assert text.rstrip().endswith("Now: 2027-01-30T13:40 (Saturday). User's city: Jaipur.")


def test_v2_adds_rule_and_calendar_before_now():
    text = render_system(CTX, version="v2")
    v1 = render_system(CTX, version="v1")
    assert text.startswith(v1[: v1.index("\n\nNow: ")])  # instructions and tools unchanged
    assert text.index("6. If a parameter") < text.index("7. Spoken numbers")
    assert text.index("7. Spoken numbers") < text.index("Calendar:") < text.index("Now: ")
    assert text.rstrip().endswith("User's city: Jaipur.")


def test_calendar_covers_this_week_and_next_from_monday():
    line = calendar_line(CTX.dt)
    assert line.startswith("Calendar: this week Mon 2027-01-25, ")
    assert "Sat 2027-01-30" in line and "Sun 2027-01-31; next week Mon 2027-02-01" in line
    assert line.endswith("Sun 2027-02-07.")
    # crosses a year boundary
    assert "next week Mon 2027-01-04" in calendar_line(Context(now="2026-12-31T09:00", city="Pune").dt)


def test_unknown_version_is_rejected():
    with pytest.raises(ValueError):
        render_system(CTX, version="v3")
