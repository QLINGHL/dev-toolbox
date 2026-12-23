"""Tests for toolbox.llmtools.validate_schema / validate_output
and the ``schema`` CLI command.

Runs two ways:
    python tests/test_schema.py   # plain assert runner, no dependencies
    pytest tests/                 # the same functions are pytest tests
"""

import io
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from toolbox import cli, llmtools  # noqa: E402

SCHEMA = {
    "type": "object",
    "required": ["name", "age"],
    "additional_properties": False,
    "properties": {
        "name": {"type": "string", "min_length": 1, "max_length": 50},
        "age": {"type": "integer", "minimum": 0, "maximum": 150},
        "role": {"type": "string", "enum": ["admin", "user"]},
    },
}


def _fields(report):
    return {field["field"]: field for field in report["fields"]}


def test_valid_output_passes_every_field():
    report = llmtools.validate_schema(
        {"name": "Li", "age": 30, "role": "admin"}, SCHEMA
    )
    assert report["valid"] is True
    assert report["issues"] == []
    assert report["checked"] == 3
    assert all(f["status"] == "pass" for f in report["fields"])


def test_output_extracted_from_prose_and_fence():
    text = 'Sure! Here it is:\n```json\n{"name": "Li", "age": 30}\n```\nDone.'
    report = llmtools.validate_output(text, SCHEMA)
    assert report["valid"] is True
    assert report["data"] == {"name": "Li", "age": 30}


def test_every_violation_reported_at_once():
    report = llmtools.validate_schema(
        {"age": 200, "role": "root", "extra": 1}, SCHEMA
    )
    assert report["valid"] is False
    fields = _fields(report)
    assert fields["name"]["issues"] == ["required field is missing"]
    assert "above maximum 150" in fields["age"]["issues"][0]
    assert "is not one of" in fields["role"]["issues"][0]
    assert "unexpected field" in fields["extra"]["issues"][0]
    assert len(report["issues"]) == 4


def test_type_mismatch_is_one_clear_issue():
    report = llmtools.validate_schema(
        {"name": "Li", "age": "thirty"}, SCHEMA
    )
    age = _fields(report)["age"]
    assert age["status"] == "fail"
    assert age["issues"] == ["expected integer, got string"]


def test_boolean_is_not_a_number_and_integer_is():
    schema = {"type": "object", "properties": {
        "count": {"type": "integer"},
        "score": {"type": "number"},
    }}
    bad = llmtools.validate_schema({"count": True, "score": False}, schema)
    assert bad["valid"] is False
    assert _fields(bad)["count"]["issues"] == [
        "expected integer, got boolean"
    ]
    good = llmtools.validate_schema({"count": 3, "score": 3}, schema)
    assert good["valid"] is True
    fraction = llmtools.validate_schema({"count": 3.5}, schema)
    assert fraction["valid"] is False


def test_enum_is_type_sensitive():
    schema = {"type": "object",
              "properties": {"flag": {"enum": [1, "yes"]}}}
    assert llmtools.validate_schema({"flag": 1}, schema)["valid"] is True
    # True == 1 in Python, but JSON true is not the number 1.
    assert llmtools.validate_schema({"flag": True}, schema)["valid"] is False


def test_numeric_range_bounds_are_inclusive():
    schema = {"type": "object", "properties": {
        "age": {"type": "integer", "minimum": 0, "maximum": 150}}}
    for ok in (0, 150):
        assert llmtools.validate_schema({"age": ok}, schema)["valid"] is True
    below = llmtools.validate_schema({"age": -1}, schema)
    assert "below minimum 0" in below["issues"][0]


def test_string_length_counts_characters():
    schema = {"type": "object", "properties": {
        "name": {"type": "string", "min_length": 2, "max_length": 3}}}
    assert llmtools.validate_schema({"name": "李雷"}, schema)["valid"] is True
    short = llmtools.validate_schema({"name": "李"}, schema)
    assert "length 1 is below min_length 2" in short["issues"][0]
    long = llmtools.validate_schema({"name": "abcd"}, schema)
    assert "length 4 is above max_length 3" in long["issues"][0]


def test_nested_object_paths_and_parent_rollup():
    schema = {"type": "object", "properties": {
        "address": {"type": "object", "required": ["city"],
                    "properties": {
                        "city": {"type": "string", "min_length": 1},
                        "zip": {"type": "string"}}}}}
    report = llmtools.validate_schema(
        {"address": {"city": "", "zip": "210000"}}, schema
    )
    fields = _fields(report)
    assert fields["address.city"]["status"] == "fail"
    assert fields["address.zip"]["status"] == "pass"
    # A passing parent over a failing child would be a lie.
    assert fields["address"]["status"] == "fail"
    assert "address.city" in fields["address"]["issues"][0]
    missing = llmtools.validate_schema({"address": {}}, schema)
    assert _fields(missing)["address.city"]["issues"] == [
        "required field is missing"
    ]


def test_array_items_and_size():
    schema = {"type": "object", "properties": {
        "tags": {"type": "array", "min_items": 1, "max_items": 3,
                 "items": {"type": "string"}}}}
    report = llmtools.validate_schema({"tags": ["a", 2, "c"]}, schema)
    fields = _fields(report)
    assert fields["tags[0]"]["status"] == "pass"
    assert fields["tags[1]"]["issues"] == ["expected string, got integer"]
    assert fields["tags"]["status"] == "fail"
    empty = llmtools.validate_schema({"tags": []}, schema)
    assert "below min_items 1" in _fields(empty)["tags"]["issues"][0]
    many = llmtools.validate_schema({"tags": ["a"] * 4}, schema)
    assert "above max_items 3" in _fields(many)["tags"]["issues"][0]


def test_root_array_and_nullable_field():
    schema = {"type": "array", "items": {"type": "integer"}}
    report = llmtools.validate_output("[1, 2, \"three\"]", schema)
    assert report["valid"] is False
    assert _fields(report)["$[2]"]["status"] == "fail"
    nullable = {"type": "object", "properties": {
        "nick": {"type": ["string", "null"]}}}
    assert llmtools.validate_schema({"nick": None}, nullable)["valid"] is True
    assert llmtools.validate_schema({"nick": 5}, nullable)["valid"] is False


def test_extra_fields_allowed_by_default_and_listed():
    schema = {"type": "object",
              "properties": {"name": {"type": "string"}}}
    report = llmtools.validate_schema(
        {"name": "Li", "note": "hi"}, schema
    )
    assert report["valid"] is True
    assert _fields(report)["note"]["status"] == "pass"


def test_no_json_in_text_is_a_failed_report_not_an_exception():
    report = llmtools.validate_output("sorry, I cannot do that", SCHEMA)
    assert report["valid"] is False
    assert report["data"] is None
    assert "no valid JSON" in report["issues"][0]


def test_malformed_schema_raises_and_names_the_spot():
    bad_schemas = [
        {"type": "object", "requried": ["name"]},          # typo'd key
        {"type": "str"},                                    # unknown type
        {"type": []},                                       # empty type list
        {"type": "integer", "minimum": 10, "maximum": 5},   # inverted range
        {"type": "string", "minimum": 1},                   # wrong-kind rule
        {"type": "string", "min_length": -1},
        {"type": "string", "min_length": 5, "max_length": 2},
        {"enum": []},
        {"type": "object", "required": ["a", "a"]},
        {"type": "object", "required": "name"},
        {"type": "object", "additional_properties": "no"},
        {"type": "array", "items": {"type": "nope"}},
        {"type": "object",
         "properties": {"age": {"type": "integer", "minimum": "0"}}},
    ]
    for schema in bad_schemas:
        try:
            llmtools.validate_schema({}, schema)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {schema!r}")
    try:
        llmtools.validate_schema(
            {}, {"properties": {"age": {"type": "nope"}}}
        )
    except ValueError as exc:
        assert "schema.properties.age" in str(exc)
    else:
        raise AssertionError("expected ValueError naming the nested spot")


def test_bad_argument_types_raise():
    for call in (
        lambda: llmtools.validate_schema({}, "not a schema"),
        lambda: llmtools.validate_output(42, SCHEMA),
        lambda: llmtools.validate_output("{}", None),
    ):
        try:
            call()
        except TypeError:
            pass
        else:
            raise AssertionError("expected TypeError")


def test_cli_schema_pass_plain_and_json():
    schema = json.dumps(SCHEMA)
    out = cli.run(["schema", "--schema", schema,
                   'Result: {"name": "Li", "age": 30}'])
    assert out.startswith("valid: 2 field(s) checked")
    assert "- pass: name" in out and "- pass: age" in out
    parsed = json.loads(cli.run(
        ["schema", "--schema", schema, "--json",
         '{"name": "Li", "age": 30}']
    ))
    assert parsed["valid"] is True and parsed["checked"] == 2


def test_cli_schema_failure_raises_with_report():
    schema = json.dumps(SCHEMA)
    try:
        cli.run(["schema", "--schema", schema, '{"age": 200}'])
    except cli.InvalidPromptError as exc:
        text = str(exc)
        assert text.startswith("invalid: 2 issue(s)")
        assert "- fail: name: required field is missing" in text
        assert "- fail: age:" in text
    else:
        raise AssertionError("expected InvalidPromptError")
    try:
        cli.run(["schema", "--schema", schema, "--json", "no json here"])
    except cli.InvalidPromptError as exc:
        assert json.loads(str(exc))["valid"] is False
    else:
        raise AssertionError("expected InvalidPromptError")


def test_cli_schema_file_schema_file_and_stdin():
    with tempfile.TemporaryDirectory() as tmp:
        out_path = Path(tmp) / "out.txt"
        schema_path = Path(tmp) / "schema.json"
        out_path.write_text(
            'model said: {"name": "Li", "age": 30}', encoding="utf-8"
        )
        schema_path.write_text(json.dumps(SCHEMA), encoding="utf-8")
        out = cli.run(["schema", "--schema-file", str(schema_path),
                       "--file", str(out_path)])
        assert out.startswith("valid:")
    stdin = sys.stdin
    sys.stdin = io.StringIO('{"name": "Li", "age": 30}')
    try:
        out = cli.run(["schema", "--schema", json.dumps(SCHEMA)])
    finally:
        sys.stdin = stdin
    assert out.startswith("valid:")


def test_cli_schema_argument_errors():
    schema = json.dumps(SCHEMA)
    for bad in (
        ["schema", '{"name": "Li"}'],                       # no schema
        ["schema", "--schema", schema,
         "--schema-file", "s.json", "{}"],                  # both schemas
        ["schema", "--schema", schema,
         "--file", "out.txt", "{}"],                        # text and file
        ["schema", "--schema", "not json", "{}"],
        ["schema", "--schema", '["not", "an", "object"]', "{}"],
        ["schema", "--schema", '{"type": "nope"}', "{}"],   # malformed schema
        ["schema", "--schema", schema,
         "--file", "/nonexistent/out.txt"],
        ["schema", "--schema-file", "/nonexistent/s.json", "{}"],
    ):
        try:
            cli.run(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {bad}")


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(f"\nAll {len(tests)} tests passed.")
