"""Tests for toolbox.llmtools.extract_json.

Runs two ways:
    python tests/test_llmtools.py   # plain assert runner, no dependencies
    pytest tests/                   # the same functions are pytest tests
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from toolbox import cli, llmtools  # noqa: E402


def test_bare_object():
    assert llmtools.extract_json('{"a": 1, "b": [1, 2]}') == {"a": 1, "b": [1, 2]}


def test_bare_array():
    assert llmtools.extract_json('[1, "two", {"three": 3}]') == [
        1,
        "two",
        {"three": 3},
    ]


def test_fenced_json_block():
    text = '```json\n{"name": "Muse", "score": 9}\n```'
    assert llmtools.extract_json(text) == {"name": "Muse", "score": 9}


def test_fenced_block_without_language():
    text = '```\n{"a": 1}\n```'
    assert llmtools.extract_json(text) == {"a": 1}


def test_prose_around_json():
    text = 'Sure! Here is the result: {"ok": true} Hope that helps.'
    assert llmtools.extract_json(text) == {"ok": True}


def test_prose_then_fenced_block():
    text = 'Here you go:\n```json\n{"x": [1, 2, 3]}\n```\nDone.'
    assert llmtools.extract_json(text) == {"x": [1, 2, 3]}


def test_invalid_brace_before_valid_json_is_skipped():
    # A stray "{not json}" must not stop the scan for the real payload.
    text = 'Example format: {not json} but actual: {"a": 1}'
    assert llmtools.extract_json(text) == {"a": 1}


def test_braces_inside_json_strings():
    text = '{"text": "a {b} c", "n": 1}'
    assert llmtools.extract_json(text) == {"text": "a {b} c", "n": 1}


def test_nested_structure():
    text = 'Result:\n{"user": {"name": "Li", "tags": ["a", "b"]}, "count": 2}'
    assert llmtools.extract_json(text) == {
        "user": {"name": "Li", "tags": ["a", "b"]},
        "count": 2,
    }


def test_lead_in_inside_fence():
    text = '```json\nHere it is: {"a": 1}\n```'
    assert llmtools.extract_json(text) == {"a": 1}


def test_no_json_raises_value_error():
    for bad in ["", "hello world", "no braces at all", "{not json}", "```json\nnope\n```"]:
        try:
            llmtools.extract_json(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {bad!r}")


def test_non_string_raises_type_error():
    try:
        llmtools.extract_json({"a": 1})
    except TypeError:
        pass
    else:
        raise AssertionError("expected TypeError for non-str input")


def test_cli_extract_json():
    import json

    out = cli.run(["extract_json", 'Here: {"a": 1, "b": 2}'])
    assert json.loads(out) == {"a": 1, "b": 2}
    out = cli.run(["extract_json", '```json\n{"x": true}\n```'])
    assert json.loads(out) == {"x": True}


def test_cosine_identical_vectors_is_one():
    assert llmtools.cosine_similarity([1, 2, 3], [1, 2, 3]) == 1.0


def test_cosine_scaled_vectors_is_one():
    # Magnitude does not matter -- embedding search ranks by direction.
    assert abs(llmtools.cosine_similarity([1, 2], [2, 4]) - 1.0) < 1e-12


def test_cosine_orthogonal_is_zero():
    assert llmtools.cosine_similarity([1, 0], [0, 1]) == 0.0


def test_cosine_opposite_is_minus_one():
    assert abs(llmtools.cosine_similarity([1, 2], [-1, -2]) - (-1.0)) < 1e-12


def test_cosine_known_value():
    # dot = 32, |a| = 5, |b| = sqrt(41) -> 32 / (5 * sqrt(41))
    import math

    score = llmtools.cosine_similarity([3, 4], [4, 5])
    assert abs(score - 32 / (5 * math.sqrt(41))) < 1e-12


def test_cosine_mismatched_lengths_raise():
    for a, b in [([1, 2], [1]), ([1], [1, 2, 3])]:
        try:
            llmtools.cosine_similarity(a, b)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {a!r} vs {b!r}")


def test_cosine_empty_or_zero_vector_raises():
    for a, b in [([], [1]), ([1], []), ([0, 0], [1, 2]), ([1, 2], [0, 0])]:
        try:
            llmtools.cosine_similarity(a, b)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {a!r} vs {b!r}")


def test_cosine_non_numeric_raises_type_error():
    for a, b in [([1, "x"], [1, 2]), ("ab", [1, 2]), ([1, True], [1, 2]), (5, [1, 2])]:
        try:
            llmtools.cosine_similarity(a, b)
        except TypeError:
            pass
        else:
            raise AssertionError(f"expected TypeError for {a!r} vs {b!r}")


def test_text_cosine_identical_is_one():
    assert abs(llmtools.text_cosine_similarity("hello world", "world hello") - 1.0) < 1e-12


def test_text_cosine_disjoint_is_zero():
    assert llmtools.text_cosine_similarity("hello world", "goodbye moon") == 0.0


def test_text_cosine_partial_overlap():
    # "hello world" vs "hello there": dot=1, |a|=sqrt(2), |b|=sqrt(2) -> 0.5
    assert abs(llmtools.text_cosine_similarity("hello world", "hello there") - 0.5) < 1e-12


def test_text_cosine_case_insensitive_and_ignores_punctuation():
    assert abs(llmtools.text_cosine_similarity("Hello, World!", "hello world") - 1.0) < 1e-12


def test_text_cosine_repeated_words_count():
    # "cat cat dog" vs "cat dog dog": dot=4, |a|=|b|=sqrt(5) -> 0.8
    assert abs(llmtools.text_cosine_similarity("cat cat dog", "cat dog dog") - 0.8) < 1e-12


def test_text_cosine_cjk_characters_are_tokens():
    # "你好世界" vs "你好": dot=2, |a|=2, |b|=sqrt(2) -> 1/sqrt(2)
    import math

    score = llmtools.text_cosine_similarity("你好世界", "你好")
    assert abs(score - 1 / math.sqrt(2)) < 1e-12


def test_text_cosine_empty_or_no_words_raises():
    for a, b in [("", "hello"), ("hello", ""), ("!!!", "hello"), ("   ", "x")]:
        try:
            llmtools.text_cosine_similarity(a, b)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {a!r} vs {b!r}")


def test_text_cosine_non_string_raises_type_error():
    try:
        llmtools.text_cosine_similarity(["hello"], "hello")
    except TypeError:
        pass
    else:
        raise AssertionError("expected TypeError for non-str input")


def test_cli_cosine_vectors():
    out = cli.run(["cosine", "1 2 3", "1 2 3"])
    assert out == "1.0000"
    out = cli.run(["cosine", "1,0", "0,1"])
    assert out == "0.0000"


def test_cli_cosine_text_mode():
    out = cli.run(["cosine", "hello world", "hello there", "--text"])
    assert out == "0.5000"


def test_render_prompt_basic():
    assert (
        llmtools.render_prompt(
            "You are a {{role}}. Summarise this {{language}} text.",
            {"role": "translator", "language": "French"},
        )
        == "You are a translator. Summarise this French text."
    )


def test_render_prompt_whitespace_inside_braces():
    assert (
        llmtools.render_prompt("Hello {{ name }}!", {"name": "Li"})
        == "Hello Li!"
    )


def test_render_prompt_repeated_placeholder():
    assert (
        llmtools.render_prompt("{{x}} and {{x}}", {"x": "a"}) == "a and a"
    )


def test_render_prompt_no_placeholders_is_unchanged():
    assert llmtools.render_prompt("plain text", {"unused": 1}) == "plain text"
    assert llmtools.render_prompt("plain text") == "plain text"
    assert llmtools.render_prompt("") == ""


def test_render_prompt_missing_variable_names_it():
    try:
        llmtools.render_prompt("Hi {{name}}, you are {{role}}.", {"name": "Li"})
    except ValueError as exc:
        assert "role" in str(exc)
        assert "name" not in str(exc)  # supplied variables are not reported
    else:
        raise AssertionError("expected ValueError for missing variable")


def test_render_prompt_lists_every_missing_variable():
    try:
        llmtools.render_prompt("{{a}} {{b}} {{c}}", {})
    except ValueError as exc:
        assert str(exc) == "render_prompt missing variable(s): a, b, c"
    else:
        raise AssertionError("expected ValueError for missing variables")


def test_render_prompt_unmatched_braces_are_literal():
    # A stray "{{" or a non-identifier placeholder is not a variable.
    assert llmtools.render_prompt("use {{ for dicts", {}) == "use {{ for dicts"
    assert (
        llmtools.render_prompt("{{not-a-name}} stays", {})
        == "{{not-a-name}} stays"
    )


def test_render_prompt_non_string_value_is_converted():
    assert llmtools.render_prompt("count {{n}}", {"n": 42}) == "count 42"


def test_render_prompt_bad_types_raise():
    for template, variables in [
        (42, {}),
        ("{{x}}", ["x"]),
        ("{{x}}", "x"),
    ]:
        try:
            llmtools.render_prompt(template, variables)
        except TypeError:
            pass
        else:
            raise AssertionError(
                f"expected TypeError for {template!r}, {variables!r}"
            )


def test_list_prompt_variables_order_and_dedup():
    assert llmtools.list_prompt_variables(
        "{{role}}: {{text}} ({{role}} again, {{text}})"
    ) == ["role", "text"]
    assert llmtools.list_prompt_variables("no placeholders") == []
    assert llmtools.list_prompt_variables("{{ not-a-name }} {{ ok }}") == ["ok"]


def test_cli_prompt_renders_and_reports_missing():
    out = cli.run(
        ["prompt", "You are a {{role}}.", "--var", "role=translator"]
    )
    assert out == "You are a translator."
    try:
        cli.run(["prompt", "Hi {{name}}"])
    except ValueError as exc:
        assert "name" in str(exc)
    else:
        raise AssertionError("expected ValueError for missing CLI variable")


def test_cli_prompt_list_vars():
    out = cli.run(
        ["prompt", "{{role}}: {{text}} ({{role}})", "--list-vars"]
    )
    assert out == "role\ntext"


def test_cli_prompt_var_must_be_name_equals_value():
    for bad in [["prompt", "{{x}}", "--var", "no-equals"], ["prompt", "{{x}}", "--var", "1bad=v"]]:
        try:
            cli.run(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {bad!r}")


def test_redact_email():
    assert llmtools.redact("mail me at liu@example.com please") == (
        "mail me at [EMAIL] please"
    )
    assert llmtools.redact("a.b_c+d@sub.domain.co.uk") == "[EMAIL]"


def test_redact_phone_plain_and_prefixed():
    assert llmtools.redact("call 13812345678") == "call [PHONE]"
    assert llmtools.redact("call +86 138 1234 5678") == "call [PHONE]"
    assert llmtools.redact("call 138-1234-5678 now") == "call [PHONE] now"


def test_redact_api_key_shapes():
    assert llmtools.redact("key sk-abcdefghij1234567890") == "key [API_KEY]"
    assert llmtools.redact("key sk-proj-abcdefghij1234567890") == "key [API_KEY]"
    assert (
        llmtools.redact("token ghp_" + "a" * 36)
        == "token [API_KEY]"
    )
    assert llmtools.redact("key AKIAIOSFODNN7EXAMPLE") == "key [API_KEY]"
    assert llmtools.redact("token xoxb-123456789012-abcdef") == "token [API_KEY]"
    assert (
        llmtools.redact("pat github_pat_" + "a" * 22 + "_" + "b" * 59)
        == "pat [API_KEY]"
    )


def test_redact_key_value_pairs_keep_key_name():
    assert llmtools.redact("api_key=abc123") == "api_key=[API_KEY]"
    assert llmtools.redact("secret: hunter2") == "secret: [API_KEY]"
    assert llmtools.redact('token="abc123"') == 'token=[API_KEY]'


def test_redact_mixed_text_and_report_counts():
    report = llmtools.redact_report(
        "hi liu@example.com, call 13812345678, key sk-abcdefghij1234567890"
    )
    assert report["text"] == "hi [EMAIL], call [PHONE], key [API_KEY]"
    assert report["counts"] == {"email": 1, "phone": 1, "api_key": 1}
    assert llmtools.redact_report("nothing sensitive here")["counts"] == {
        "email": 0,
        "phone": 0,
        "api_key": 0,
    }


def test_redact_clean_text_unchanged():
    text = "Summarise this RAG chunk for the report."
    assert llmtools.redact(text) == text
    assert llmtools.redact("") == ""


def test_redact_order_number_dates_versions_unchanged():
    assert llmtools.redact("订单号 20260123456") == "订单号 20260123456"
    assert llmtools.redact("order 12345678901") == "order 12345678901"
    assert llmtools.redact("on 2026-11-24, v1.2.3 released") == (
        "on 2026-11-24, v1.2.3 released"
    )
    assert llmtools.redact("see https://example.com/docs") == (
        "see https://example.com/docs"
    )


def test_redact_bad_types_raise():
    for bad in [42, None, ["x"]]:
        for func in (llmtools.redact, llmtools.redact_report):
            try:
                func(bad)
            except TypeError:
                pass
            else:
                raise AssertionError(
                    f"expected TypeError for {func.__name__}({bad!r})"
                )


def test_cli_redact_and_report():
    out = cli.run(["redact", "mail liu@example.com or call 13812345678"])
    assert out == "mail [EMAIL] or call [PHONE]"
    import json

    report = json.loads(
        cli.run(["redact", "key sk-abcdefghij1234567890", "--report"])
    )
    assert report["text"] == "key [API_KEY]"
    assert report["counts"] == {"email": 0, "phone": 0, "api_key": 1}


def test_fit_short_text_unchanged():
    text = "hello world"
    assert llmtools.fit_text(text, 100) == text
    report = llmtools.fit_report(text, 100)
    assert report == {
        "text": text,
        "original_tokens": llmtools.estimate_tokens(text),
        "fitted_tokens": llmtools.estimate_tokens(text),
        "truncated_tokens": 0,
        "truncated": False,
    }


def test_fit_empty_text():
    assert llmtools.fit_text("", 10) == ""
    assert llmtools.fit_report("", 10)["truncated"] is False


def test_fit_keeps_head_and_tail_within_budget():
    words = [f"word{i}" for i in range(100)]
    text = " ".join(words)
    budget = 40
    report = llmtools.fit_report(text, budget)
    assert report["truncated"] is True
    assert report["fitted_tokens"] <= budget
    assert report["text"].startswith("word0 word1")
    assert report["text"].endswith("word99")
    assert "[truncated " in report["text"]
    assert "tokens]" in report["text"]
    # The marker reports exactly the tokens cut from the middle.
    assert report["truncated_tokens"] == (
        report["original_tokens"]
        - llmtools.estimate_tokens(
            report["text"].split("... [truncated")[0].rstrip()
        )
        - llmtools.estimate_tokens(
            report["text"].split("tokens] ...")[1].lstrip()
        )
    )


def test_fit_marker_count_matches_report():
    text = " ".join(f"word{i}" for i in range(60))
    report = llmtools.fit_report(text, 16)
    import re

    match = re.search(r"\[truncated (\d+) tokens\]", report["text"])
    assert match is not None
    assert int(match.group(1)) == report["truncated_tokens"]
    assert report["fitted_tokens"] <= 16


def test_fit_head_ratio_shifts_kept_text():
    text = " ".join(f"w{i}" for i in range(80))
    mostly_head = llmtools.fit_text(text, 20, head_ratio=0.8)
    mostly_tail = llmtools.fit_text(text, 20, head_ratio=0.2)
    head_words = lambda out: out.split("... [truncated")[0].split()
    tail_words = lambda out: out.split("tokens] ...")[1].split()
    assert len(head_words(mostly_head)) > len(head_words(mostly_tail))
    assert len(tail_words(mostly_head)) < len(tail_words(mostly_tail))


def test_fit_cjk_text_never_splits_characters():
    text = "这是一个很长的中文句子" * 10
    report = llmtools.fit_report(text, 40)
    assert report["truncated"] is True
    assert report["fitted_tokens"] <= 40
    assert report["text"].startswith("这是一个很长的中文句子")
    assert report["text"].endswith("这是一个很长的中文句子")
    assert "[truncated " in report["text"]


def test_fit_budget_validation():
    text = " ".join(f"word{i}" for i in range(50))
    for bad_budget in [0, -5, 10.5, True, "20"]:
        try:
            llmtools.fit_text(text, bad_budget)
        except (TypeError, ValueError):
            pass
        else:
            raise AssertionError(
                f"expected TypeError/ValueError for budget={bad_budget!r}"
            )
    for bad_ratio in [0, 1, -0.5, 1.5, "0.5", None]:
        try:
            llmtools.fit_text(text, 20, head_ratio=bad_ratio)
        except (TypeError, ValueError):
            pass
        else:
            raise AssertionError(
                f"expected TypeError/ValueError for head_ratio={bad_ratio!r}"
            )
    # Budget too small to hold the marker plus head and tail.
    try:
        llmtools.fit_text(text, 10)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for budget=10")
    for bad in [42, None, ["x"]]:
        try:
            llmtools.fit_text(bad, 20)
        except TypeError:
            pass
        else:
            raise AssertionError(f"expected TypeError for fit_text({bad!r})")


def test_cli_fit_and_report():
    text = " ".join(f"word{i}" for i in range(50))
    out = cli.run(["fit", text, "--budget", "40"])
    assert out.startswith("word0 word1")
    assert out.endswith("word49")
    assert llmtools.estimate_tokens(out) <= 40
    import json

    report = json.loads(cli.run(["fit", text, "--budget", "40", "--report"]))
    assert report["truncated"] is True
    assert report["fitted_tokens"] <= 40
    assert report["text"] == out
    # Short text passes through unchanged.
    assert cli.run(["fit", "hello world", "--budget", "20"]) == "hello world"


def test_validate_valid_prompt_within_budget():
    report = llmtools.validate_prompt(
        "You are a {{role}}. Summarise: {{text}}",
        {"role": "translator", "text": "hello world"},
        budget=100,
    )
    assert report["valid"] is True
    assert report["issues"] == []
    assert report["variables"] == ["role", "text"]
    assert report["rendered"] == "You are a translator. Summarise: hello world"
    assert report["tokens"] == llmtools.estimate_tokens(report["rendered"])
    assert report["over_budget"] is False
    assert report["fit"] is None


def test_validate_missing_variables_all_named():
    report = llmtools.validate_prompt("{{a}} {{b}} {{c}}", {"b": "x"})
    assert report["valid"] is False
    assert report["missing"] == ["a", "c"]
    assert report["rendered"] is None
    assert report["tokens"] is None
    assert report["issues"] == ["missing variable(s): a, c"]


def test_validate_empty_values_are_invalid_but_zero_is_not():
    report = llmtools.validate_prompt(
        "{{a}} {{b}} {{c}} {{n}}",
        {"a": "", "b": "   ", "c": None, "n": 0},
    )
    assert report["valid"] is False
    assert report["empty"] == ["a", "b", "c"]
    assert report["issues"] == ["empty variable(s): a, b, c"]


def test_validate_unused_variables_warn_without_failing():
    report = llmtools.validate_prompt("Hi {{name}}", {"name": "Li", "extra": 1})
    assert report["valid"] is True
    assert report["unused"] == ["extra"]
    assert report["issues"] == []


def test_validate_malformed_placeholders_are_unresolved():
    report = llmtools.validate_prompt("use {{not-a-name}} and {{", {})
    assert report["valid"] is False
    assert report["unresolved"] == ["{{not-a-name}}", "{{"]
    stray = llmtools.validate_prompt("a }} b", {})
    assert stray["unresolved"] == ["}}"]


def test_validate_placeholder_inside_value_is_unresolved():
    report = llmtools.validate_prompt("{{x}}", {"x": "dear {{y}}"})
    assert report["valid"] is False
    assert report["unresolved"] == ["{{y}}"]


def test_validate_over_budget_reports_fit():
    text = " ".join(f"word{i}" for i in range(50))
    report = llmtools.validate_prompt("{{text}}", {"text": text}, budget=40)
    assert report["valid"] is False
    assert report["over_budget"] is True
    assert report["tokens"] > 40
    assert report["fit"]["truncated"] is True
    assert report["fit"]["fitted_tokens"] <= 40
    assert "over budget 40" in report["issues"][0]


def test_validate_tiny_budget_cannot_fit():
    report = llmtools.validate_prompt("{{text}}", {"text": "hello world"}, budget=2)
    assert report["valid"] is False
    assert report["over_budget"] is True
    assert report["fit"] is None
    assert "too small to truncate" in report["issues"][0]


def test_validate_no_budget_skips_budget_check():
    report = llmtools.validate_prompt("{{text}}", {"text": "word " * 100})
    assert report["valid"] is True
    assert report["budget"] is None
    assert report["over_budget"] is False


def test_validate_collects_every_issue_at_once():
    report = llmtools.validate_prompt(
        "{{a}} {{b}} {{not-a-name}}", {"a": "  "}
    )
    assert report["valid"] is False
    assert report["missing"] == ["b"]
    assert report["empty"] == ["a"]
    assert report["unresolved"] == ["{{not-a-name}}"]
    assert len(report["issues"]) == 3


def test_validate_bad_types_raise():
    for template, variables, budget, error in [
        (42, {}, None, TypeError),
        ("{{x}}", "nope", None, TypeError),
        ("{{x}}", {}, "100", TypeError),
        ("{{x}}", {}, True, TypeError),
        ("{{x}}", {}, 0, ValueError),
    ]:
        try:
            llmtools.validate_prompt(template, variables, budget=budget)
        except error:
            pass
        else:
            raise AssertionError(
                f"expected {error.__name__} for validate_prompt"
                f"({template!r}, {variables!r}, budget={budget!r})"
            )


def test_cli_validate_valid_and_json():
    out = cli.run(
        ["validate", "You are a {{role}}.", "--var", "role=translator",
         "--budget", "100"]
    )
    assert out == "valid: 1 variable(s), 7 tokens (budget 100)"
    import json

    report = json.loads(
        cli.run(
            ["validate", "--template", "Hi {{name}}",
             "--vars", '{"name": "Li"}', "--json"]
        )
    )
    assert report["valid"] is True
    assert report["rendered"] == "Hi Li"


def test_cli_validate_var_wins_over_vars_json():
    out = cli.run(
        ["validate", "Hi {{name}}", "--vars", '{"name": "Json"}',
         "--var", "name=Var", "--json"]
    )
    import json

    assert json.loads(out)["rendered"] == "Hi Var"


def test_cli_validate_invalid_raises_with_report():
    try:
        cli.run(["validate", "Hi {{name}}, {{role}}", "--var", "name=Li"])
    except cli.InvalidPromptError as exc:
        assert str(exc) == "invalid:\n- missing variable(s): role"
    else:
        raise AssertionError("expected InvalidPromptError")
    import json

    try:
        cli.run(["validate", "Hi {{name}}", "--json"])
    except cli.InvalidPromptError as exc:
        assert json.loads(str(exc))["missing"] == ["name"]
    else:
        raise AssertionError("expected InvalidPromptError")


def test_cli_validate_argument_errors():
    for bad in [
        ["validate"],
        ["validate", "{{x}}", "--template", "{{x}}"],
        ["validate", "{{x}}", "--vars", "not json"],
        ["validate", "{{x}}", "--vars", '["x"]'],
        ["validate", "{{x}}", "--var", "no-equals"],
    ]:
        try:
            cli.run(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {bad}")


def test_cli_validate_unused_warning_line():
    out = cli.run(
        ["validate", "Hi {{name}}", "--var", "name=Li", "--var", "extra=1"]
    )
    assert out.splitlines()[-1] == "warning: unused variable(s): extra"


def test_check_passes_with_expected_and_no_forbidden():
    report = llmtools.check_prompt(
        "Answer in JSON about {{topic}}",
        {"topic": "cats"},
        expect=["JSON", "cats"],
        forbid=["XML", "dogs"],
    )
    assert report["passed"] is True
    assert report["issues"] == []
    assert report["variables"] == ["topic"]
    assert report["rendered"] == "Answer in JSON about cats"
    assert report["tokens"] == llmtools.estimate_tokens(report["rendered"])
    assert report["missing_keywords"] == []
    assert report["forbidden_found"] == []


def test_check_reports_missing_and_forbidden_together():
    report = llmtools.check_prompt(
        "Answer about {{topic}} in XML",
        {"topic": "cats"},
        expect=["JSON", "cats", "dogs"],
        forbid=["XML", "YAML"],
    )
    assert report["passed"] is False
    assert report["missing_keywords"] == ["JSON", "dogs"]
    assert report["forbidden_found"] == ["XML"]
    assert report["issues"] == [
        "missing expected keyword(s): JSON, dogs",
        "forbidden keyword(s) present: XML",
    ]


def test_check_case_insensitive_by_default_and_sensitive_on_request():
    template = "Answer in JSON"
    assert llmtools.check_prompt(template, expect=["json"])["passed"] is True
    strict = llmtools.check_prompt(
        template, expect=["json"], case_sensitive=True
    )
    assert strict["passed"] is False
    assert strict["missing_keywords"] == ["json"]
    assert strict["case_sensitive"] is True
    # Forbidden matching follows the same mode.
    assert llmtools.check_prompt(
        template, forbid=["json"]
    )["forbidden_found"] == ["json"]
    assert llmtools.check_prompt(
        template, forbid=["json"], case_sensitive=True
    )["passed"] is True


def test_check_substring_matching_covers_cjk_and_phrases():
    report = llmtools.check_prompt(
        "请用中文回答：{{question}}",
        {"question": "什么是机器学习"},
        expect=["中文回答", "机器学习"],
        forbid=["英文回答"],
    )
    assert report["passed"] is True


def test_check_missing_variable_cannot_render():
    report = llmtools.check_prompt(
        "Hi {{name}}, answer in JSON",
        {},
        expect=["JSON"],
        forbid=["XML"],
    )
    assert report["passed"] is False
    assert report["missing"] == ["name"]
    assert report["rendered"] is None
    assert report["tokens"] is None
    # Nothing rendered: expected counts as missing, forbidden is
    # not reported (there is no text to find it in), and the only
    # issue named is the missing variable itself.
    assert report["missing_keywords"] == ["JSON"]
    assert report["forbidden_found"] == []
    assert report["issues"] == ["missing variable(s): name"]


def test_check_contradictory_keyword_never_passes():
    present = llmtools.check_prompt(
        "Answer in JSON", expect=["JSON"], forbid=["JSON"]
    )
    assert present["passed"] is False
    assert present["contradictory"] == ["JSON"]
    assert present["forbidden_found"] == ["JSON"]
    absent = llmtools.check_prompt(
        "Answer plainly", expect=["JSON"], forbid=["JSON"]
    )
    assert absent["passed"] is False
    assert absent["missing_keywords"] == ["JSON"]
    assert "both expected and forbidden" in absent["issues"][0]


def test_check_no_keywords_and_deduplication():
    bare = llmtools.check_prompt("Hi {{name}}", {"name": "Li"})
    assert bare["passed"] is True
    assert bare["expect"] == [] and bare["forbid"] == []
    # A single string is one keyword, duplicates collapse in order.
    report = llmtools.check_prompt(
        "JSON JSON", expect="JSON", forbid=["XML", "XML", "YAML"]
    )
    assert report["passed"] is True
    assert report["expect"] == ["JSON"]
    assert report["forbid"] == ["XML", "YAML"]


def test_check_bad_types_raise():
    for kwargs, error in [
        ({"expect": [""]}, ValueError),
        ({"expect": ["   "]}, ValueError),
        ({"forbid": [42]}, TypeError),
        ({"expect": 42}, TypeError),
    ]:
        try:
            llmtools.check_prompt("Hi", **kwargs)
        except error:
            pass
        else:
            raise AssertionError(
                f"expected {error.__name__} for check_prompt({kwargs!r})"
            )
    for template, variables in [(42, {}), ("{{x}}", "nope")]:
        try:
            llmtools.check_prompt(template, variables)
        except TypeError:
            pass
        else:
            raise AssertionError(
                f"expected TypeError for check_prompt({template!r})"
            )


def test_cli_check_pass_and_json():
    out = cli.run(
        ["check", "Answer in JSON: {{q}}", "--var", "q=hi",
         "--expect", "JSON", "--forbid", "XML"]
    )
    assert out == (
        "pass: 1 variable(s), 6 tokens, "
        "1 expected / 1 forbidden keyword(s) checked"
    )
    import json

    report = json.loads(
        cli.run(
            ["check", "--template", "Hi {{name}}",
             "--vars", '{"name": "Li"}', "--expect", "li", "--json"]
        )
    )
    assert report["passed"] is True
    assert report["rendered"] == "Hi Li"
    assert report["tokens"] == 2


def test_cli_check_failure_raises_with_report():
    try:
        cli.run(
            ["check", "Answer: {{q}}", "--var", "q=hi",
             "--expect", "JSON", "--forbid", "hi"]
        )
    except cli.InvalidPromptError as exc:
        assert str(exc) == (
            "fail:\n"
            "- missing expected keyword(s): JSON\n"
            "- forbidden keyword(s) present: hi"
        )
    else:
        raise AssertionError("expected InvalidPromptError")
    import json

    try:
        cli.run(["check", "Hi {{name}}", "--expect", "JSON", "--json"])
    except cli.InvalidPromptError as exc:
        report = json.loads(str(exc))
        assert report["passed"] is False
        assert report["missing"] == ["name"]
    else:
        raise AssertionError("expected InvalidPromptError")


def test_cli_check_case_sensitive_and_argument_errors():
    # Default matching ignores case; --case-sensitive does not.
    assert cli.run(
        ["check", "Answer in JSON", "--expect", "json"]
    ).startswith("pass:")
    try:
        cli.run(
            ["check", "Answer in JSON", "--expect", "json",
             "--case-sensitive"]
        )
    except cli.InvalidPromptError:
        pass
    else:
        raise AssertionError("expected InvalidPromptError")
    for bad in [
        ["check"],
        ["check", "{{x}}", "--template", "{{x}}"],
        ["check", "{{x}}", "--vars", "not json"],
        ["check", "{{x}}", "--expect", ""],
    ]:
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
