"""Tests for the jsonfmt tool (toolbox.texttools + CLI dispatch).

Runs two ways:
    python tests/test_jsonfmt.py   # plain assert runner, no dependencies
    pytest tests/                  # the same functions are pytest tests
"""

import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from toolbox import cli, texttools  # noqa: E402


def test_format_json_pretty_prints_object():
    assert texttools.format_json('{"b": 2, "a": 1}') == '{\n  "b": 2,\n  "a": 1\n}'
    assert texttools.format_json("[1, 2, 3]") == "[\n  1,\n  2,\n  3\n]"


def test_format_json_keeps_key_order_by_default():
    assert list(texttools.format_json('{"z": 1, "a": 2}').splitlines()) == [
        "{",
        '  "z": 1,',
        '  "a": 2',
        "}",
    ]


def test_format_json_sort_keys():
    assert texttools.format_json(
        '{"z": 1, "a": 2}', sort_keys=True
    ) == '{\n  "a": 2,\n  "z": 1\n}'


def test_format_json_indent():
    assert texttools.format_json('{"a": {"b": 1}}', indent=4) == (
        '{\n    "a": {\n        "b": 1\n    }\n}'
    )
    assert texttools.format_json('{"a": 1}', indent=0) == '{\n"a": 1\n}'


def test_format_json_minify():
    assert texttools.format_json('{ "a" : 1, "b" : [1, 2] }', minify=True) == (
        '{"a":1,"b":[1,2]}'
    )
    assert texttools.format_json('{"b": 2, "a": 1}', minify=True, sort_keys=True) == (
        '{"a":1,"b":2}'
    )


def test_format_json_keeps_unicode_and_scalars():
    assert texttools.format_json('{"name": "你好"}') == '{\n  "name": "你好"\n}'
    assert texttools.format_json("true") == "true"
    assert texttools.format_json("null") == "null"
    assert texttools.format_json("42") == "42"
    assert texttools.format_json('"hi"') == '"hi"'


def test_format_json_tolerates_surrounding_whitespace():
    assert texttools.format_json('  {"a": 1}\n') == '{\n  "a": 1\n}'


def test_format_json_invalid_reports_line_and_column():
    try:
        texttools.format_json('{"a": 1,\n"b": }')
    except ValueError as exc:
        assert "line 2" in str(exc) and "column" in str(exc)
    else:
        raise AssertionError("expected ValueError for invalid JSON")

    try:
        texttools.format_json("")
    except ValueError as exc:
        assert "line 1" in str(exc)
    else:
        raise AssertionError("expected ValueError for empty input")

    try:
        texttools.format_json("{not json}")
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for non-JSON input")


def test_format_json_bad_indent():
    try:
        texttools.format_json("{}", indent=-1)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for negative indent")


def test_validate_json():
    assert texttools.validate_json('{"a": 1}') is True
    assert texttools.validate_json("[1, 2]") is True
    assert texttools.validate_json("not json") is False
    assert texttools.validate_json("") is False


def test_cli_jsonfmt_argument():
    assert cli.run(["jsonfmt", '{"a": 1}']) == '{\n  "a": 1\n}'
    assert cli.run(["jsonfmt", '{"b": 2, "a": 1}', "--minify"]) == '{"b":2,"a":1}'
    assert cli.run(["jsonfmt", '{"b": 2, "a": 1}', "--sort-keys"]) == (
        '{\n  "a": 1,\n  "b": 2\n}'
    )
    assert cli.run(["jsonfmt", '{"a": {"b": 1}}', "--indent", "4"]) == (
        '{\n    "a": {\n        "b": 1\n    }\n}'
    )


def test_cli_jsonfmt_check():
    assert cli.run(["jsonfmt", '{"a": 1}', "--check"]) == "valid JSON"
    try:
        cli.run(["jsonfmt", "{bad", "--check"])
    except ValueError as exc:
        assert "line 1" in str(exc)
    else:
        raise AssertionError("expected ValueError for invalid JSON")


def test_cli_jsonfmt_file(tmp_path=None):
    import tempfile

    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "data.json"
        path.write_text('{"b": 2, "a": 1}', encoding="utf-8")
        assert cli.run(["jsonfmt", "--file", str(path)]) == '{\n  "b": 2,\n  "a": 1\n}'
        assert cli.run(["jsonfmt", "--file", str(path), "--minify"]) == (
            '{"b":2,"a":1}'
        )


def test_cli_jsonfmt_file_missing():
    try:
        cli.run(["jsonfmt", "--file", "no-such-file.json"])
    except ValueError as exc:
        assert "cannot read" in str(exc)
    else:
        raise AssertionError("expected ValueError for a missing file")


def test_cli_jsonfmt_text_and_file_conflict():
    try:
        cli.run(["jsonfmt", '{"a": 1}', "--file", "data.json"])
    except ValueError as exc:
        assert "not both" in str(exc)
    else:
        raise AssertionError("expected ValueError for text + --file")


def test_cli_jsonfmt_stdin(monkeypatch=None):
    old_stdin = sys.stdin
    try:
        sys.stdin = io.StringIO('{"a": 1}')
        assert cli.run(["jsonfmt"]) == '{\n  "a": 1\n}'
    finally:
        sys.stdin = old_stdin


def test_cli_jsonfmt_invalid_raises():
    try:
        cli.run(["jsonfmt", '{"a": }'])
    except ValueError as exc:
        assert "line 1" in str(exc) and "column" in str(exc)
    else:
        raise AssertionError("expected ValueError for invalid JSON")


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(f"\nAll {len(tests)} tests passed.")
