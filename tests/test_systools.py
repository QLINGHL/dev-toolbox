"""Tests for the timestamp / password / urlparse / lines tools
(toolbox.systools + CLI dispatch).

Runs two ways:
    python tests/test_systools.py   # plain assert runner, no dependencies
    pytest tests/                   # the same functions are pytest tests
"""

import json
import string
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from toolbox import cli, systools  # noqa: E402


def test_timestamp_to_iso_epoch_utc():
    assert systools.timestamp_to_iso(0, utc=True) == "1970-01-01 00:00:00Z"
    assert systools.timestamp_to_iso(1700000000, utc=True) == "2023-11-14 22:13:20Z"


def test_timestamp_to_iso_custom_format():
    assert (
        systools.timestamp_to_iso(1700000000, utc=True, fmt="%Y/%m/%d")
        == "2023/11/14"
    )
    assert (
        systools.timestamp_to_iso(1700000000, utc=True, fmt="%Y-%m-%d")
        == "2023-11-14"
    )


def test_timestamp_to_iso_negative():
    assert systools.timestamp_to_iso(-1, utc=True) == "1969-12-31 23:59:59Z"


def test_timestamp_to_iso_bad_input():
    for bad in ("abc", None, True):
        try:
            systools.timestamp_to_iso(bad, utc=True)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {bad!r}")


def test_parse_datetime_to_timestamp_iso():
    assert systools.parse_datetime_to_timestamp("1970-01-01T00:00:00Z") == 0
    assert systools.parse_datetime_to_timestamp("2023-11-14 22:13:20Z") == 1700000000
    assert (
        systools.parse_datetime_to_timestamp("2023-11-14T22:13:20+08:00")
        == 1700000000 - 8 * 3600
    )


def test_parse_datetime_to_timestamp_variants():
    assert systools.parse_datetime_to_timestamp("2024/01/02 03:04:05", utc=True) == (
        datetime(2024, 1, 2, 3, 4, 5, tzinfo=timezone.utc).timestamp()
    )
    assert systools.parse_datetime_to_timestamp("02 Jan 2024", utc=True) == (
        datetime(2024, 1, 2, tzinfo=timezone.utc).timestamp()
    )


def test_parse_datetime_round_trip_utc():
    ts = 1700000000
    text = systools.timestamp_to_iso(ts, utc=True)
    assert systools.parse_datetime_to_timestamp(text, utc=True) == ts


def test_parse_datetime_bad_input():
    for bad in ("", "not a date", "2023-13-01", "1700000000x"):
        try:
            systools.parse_datetime_to_timestamp(bad, utc=True)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {bad!r}")


def test_now_timestamp_is_recent():
    before = int(datetime.now().timestamp())
    ts = systools.now_timestamp()
    after = int(datetime.now().timestamp())
    assert before <= ts <= after


def test_generate_password_defaults():
    pwd = systools.generate_password()
    assert len(pwd) == 16
    assert any(c in string.ascii_lowercase for c in pwd)
    assert any(c in string.ascii_uppercase for c in pwd)
    assert any(c in string.digits for c in pwd)
    assert any(c in string.punctuation for c in pwd)


def test_generate_password_length_and_classes():
    pwd = systools.generate_password(24, symbols=False, digits=False)
    assert len(pwd) == 24
    assert all(c.isalpha() for c in pwd)
    assert any(c.islower() for c in pwd) and any(c.isupper() for c in pwd)


def test_generate_password_exclude_ambiguous():
    for _ in range(20):
        pwd = systools.generate_password(32, exclude_ambiguous=True)
        assert not set(pwd) & set("Il1O0")


def test_generate_password_randomness():
    assert systools.generate_password() != systools.generate_password()


def test_generate_password_bad_length():
    for bad in (0, -3):
        try:
            systools.generate_password(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for length {bad}")
    try:
        systools.generate_password(2)  # shorter than the 4 enabled classes
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for length < class count")
    try:
        systools.generate_password(
            8, symbols=False, digits=False, lowercase=False, uppercase=False
        )
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError when all classes are off")


def test_parse_url_full():
    result = systools.parse_url(
        "https://user:pass@example.com:8080/path/to?q=1&r=2#frag"
    )
    assert result == {
        "scheme": "https",
        "host": "example.com",
        "port": 8080,
        "path": "/path/to",
        "query": {"q": "1", "r": "2"},
        "fragment": "frag",
        "username": "user",
        "password": "pass",
    }


def test_parse_url_minimal():
    result = systools.parse_url("https://example.com")
    assert result["scheme"] == "https"
    assert result["host"] == "example.com"
    assert result["port"] is None
    assert result["path"] == ""
    assert result["query"] == {}
    assert result["fragment"] == ""
    assert "username" not in result


def test_parse_url_repeated_query_keys():
    result = systools.parse_url("https://example.com/?a=1&a=2&b=")
    assert result["query"] == {"a": ["1", "2"], "b": ""}


def test_parse_url_bad_input():
    for bad in ("example.com", "/just/a/path", "https://", "https://example.com:abc/"):
        try:
            systools.parse_url(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {bad!r}")


def test_count_text():
    assert systools.count_text("") == {"lines": 0, "words": 0, "chars": 0}
    assert systools.count_text("hello world\n") == {
        "lines": 1,
        "words": 2,
        "chars": 12,
    }
    assert systools.count_text("one\ntwo three\nfour") == {
        "lines": 3,
        "words": 4,
        "chars": 18,
    }
    assert systools.count_text("a\n\nb\n") == {"lines": 3, "words": 2, "chars": 5}


def test_count_file_and_files(tmp_path=None):
    with tempfile.TemporaryDirectory() as tmpdir:
        first = Path(tmpdir) / "a.txt"
        second = Path(tmpdir) / "b.txt"
        first.write_text("hello world\nfoo\n", encoding="utf-8")
        second.write_text("one", encoding="utf-8")
        assert systools.count_file(str(first)) == {
            "path": str(first),
            "lines": 2,
            "words": 3,
            "chars": 16,
        }
        per_file, totals = systools.count_files([str(first), str(second)])
        assert len(per_file) == 2
        assert totals == {"lines": 3, "words": 4, "chars": 19}


def test_count_file_missing():
    try:
        systools.count_file("no-such-file.txt")
    except ValueError as exc:
        assert "cannot read" in str(exc)
    else:
        raise AssertionError("expected ValueError for a missing file")


def test_cli_timestamp_number_utc():
    assert (
        cli.run(["timestamp", "0", "--utc"]) == "1970-01-01 00:00:00Z"
    )
    assert (
        cli.run(["timestamp", "1700000000", "--utc"]) == "2023-11-14 22:13:20Z"
    )


def test_cli_timestamp_date_string():
    assert cli.run(["timestamp", "1970-01-01T00:00:00Z"]) == "0"
    assert cli.run(["timestamp", "2023-11-14 22:13:20Z"]) == "1700000000"


def test_cli_timestamp_now():
    before = int(datetime.now().timestamp())
    ts = int(cli.run(["timestamp", "now"]))
    after = int(datetime.now().timestamp())
    assert before <= ts <= after
    bare = int(cli.run(["timestamp"]))
    assert before <= bare <= int(datetime.now().timestamp())


def test_cli_timestamp_bad_input():
    try:
        cli.run(["timestamp", "not-a-date"])
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for an unparseable value")


def test_cli_password():
    pwd = cli.run(["password"])
    assert len(pwd) == 16
    assert len(cli.run(["password", "--length", "8"])) == 8
    assert all(c.isalnum() for c in cli.run(["password", "--no-symbols"]))
    assert not set(cli.run(["password", "--no-ambiguous"])) & set("Il1O0")


def test_cli_urlparse():
    out = cli.run(["urlparse", "https://example.com:8080/p?a=1#x"])
    assert "scheme: https" in out
    assert "host: example.com" in out
    assert "port: 8080" in out
    assert "path: /p" in out
    assert "fragment: x" in out
    parsed = json.loads(cli.run(["urlparse", "https://example.com/p?a=1", "--json"]))
    assert parsed["scheme"] == "https" and parsed["query"] == {"a": "1"}


def test_cli_urlparse_bad_input():
    try:
        cli.run(["urlparse", "example.com"])
    except ValueError as exc:
        assert "scheme" in str(exc)
    else:
        raise AssertionError("expected ValueError for a URL without a scheme")


def test_cli_lines():
    with tempfile.TemporaryDirectory() as tmpdir:
        first = Path(tmpdir) / "a.txt"
        second = Path(tmpdir) / "b.txt"
        first.write_text("hello world\nfoo\n", encoding="utf-8")
        second.write_text("one", encoding="utf-8")
        out = cli.run(["lines", str(first)])
        assert out.split() == ["2", "3", "16", str(first)]
        out = cli.run(["lines", str(first), str(second)])
        rows = [row.split() for row in out.splitlines()]
        assert rows[0] == ["2", "3", "16", str(first)]
        assert rows[1] == ["1", "1", "3", str(second)]
        assert rows[2] == ["3", "4", "19", "total"]
        parsed = json.loads(cli.run(["lines", str(first), "--json"]))
        assert parsed["files"][0]["lines"] == 2
        assert parsed["total"] == {"lines": 2, "words": 3, "chars": 16}


def test_cli_lines_missing_file():
    try:
        cli.run(["lines", "no-such-file.txt"])
    except ValueError as exc:
        assert "cannot read" in str(exc)
    else:
        raise AssertionError("expected ValueError for a missing file")


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(f"\nAll {len(tests)} tests passed.")
