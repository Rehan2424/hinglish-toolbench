from datetime import datetime

from htb.whatsapp import parse_export, to_records

ANDROID = """\
01/12/26, 9:05 am - Messages and calls are end-to-end encrypted. No one outside of this chat can read them.
01/12/26, 9:41 am - Mummy: kal subah 7 baje ka alarm lagao
01/12/26, 9:42 am - Mummy: Riya ko 500 bhej do
grocery ke liye
01/12/26, 9:43 pm - Rehan: Kitne baje?
01/12/26, 9:44 pm - Mummy: <Media omitted>
01/12/26, 21:45 - Mummy: शाम 7 बजे
"""

IOS = "[01/12/2026, 12:30:05 PM] Didi: parso ki Jaipur train dikhao\n"


def test_android_export_with_multiline_and_skips():
    msgs = parse_export(ANDROID)
    assert [m["sender"] for m in msgs] == ["Mummy", "Mummy", "Rehan", "Mummy"]
    assert msgs[0]["time"] == datetime(2026, 12, 1, 9, 41)
    assert msgs[1]["text"] == "Riya ko 500 bhej do\ngrocery ke liye"
    assert msgs[2]["time"] == datetime(2026, 12, 1, 21, 43)   # 9:43 pm
    assert msgs[3]["time"] == datetime(2026, 12, 1, 21, 45)   # 24-hour clock
    assert msgs[3]["text"] == "शाम 7 बजे"


def test_ios_export():
    (m,) = parse_export(IOS)
    assert m["sender"] == "Didi" and m["time"] == datetime(2026, 12, 1, 12, 30)
    assert m["text"] == "parso ki Jaipur train dikhao"


def test_records_are_anonymous_and_keep_app_turns():
    recs = to_records(parse_export(ANDROID), "Mummy", "w1", "Bhopal")
    assert [r["role"] for r in recs] == ["user", "user", "app", "user"]
    assert recs[0] == {"id": "w1-001", "writer": "w1", "city": "Bhopal", "now": "2026-12-01T09:41",
                       "role": "user", "text": "kal subah 7 baje ka alarm lagao"}
    assert all("Mummy" not in str(r) and "Rehan" not in str(r) for r in recs)
