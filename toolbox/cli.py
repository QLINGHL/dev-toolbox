"""Command-line interface: python -m toolbox <command> [args]

Commands:
    slugify  "Hello World!"        -> hello-world
    snake    "helloWorld-foo bar"  -> hello_world_foo_bar
    camel    "hello_world"         -> helloWorld   (--upper for PascalCase)
    b64      "hello"               -> aGVsbG8=     (--decode to reverse)
    hash     "hello"               -> sha256 hex digest (--algo md5|sha1|sha256)
    extract_json 'Here: {"a": 1}' -> {"a": 1} (pretty-printed)
    tokens   "hello world"         -> 4 (offline estimate; --detail for breakdown)
    cosine   "1 2 3" "4 5 6"        -> 0.9746 (cosine similarity of two vectors)
    cosine   "hello world" "hello" --text -> 0.7071 (word-frequency similarity)
    chunk    "long text ..." --size 500 --overlap 50 --by tokens
                                        -> chunks separated by a --- line (--json for a JSON list)
    prompt   "You are a {{role}}." --var role=translator
                                        -> You are a translator. (missing variable is an error)
    redact   "call me at 13812345678"  -> call me at [PHONE] (--report for JSON + counts)
    fit      "long text ..." --budget 100 -> head ... [truncated N tokens] ... tail
                                        (--head-ratio 0.7 keeps more of the head;
                                         --report for JSON + token counts)
    validate "You are a {{role}}." --var role=translator --budget 100
                                        -> valid: 1 variable(s), 7 tokens (budget 100)
                                        (--template TEXT instead of the argument,
                                         --vars '{"role": "translator"}' as JSON,
                                         --json for the full report;
                                         an invalid prompt prints its issues
                                         and exits 2, for CI gates)
    check    "Answer in JSON: {{q}}" --var q=hi --expect JSON --forbid XML
                                        -> pass: 1 variable(s), 6 tokens,
                                           1 expected / 1 forbidden keyword(s) checked
                                        (--template/--vars as in validate;
                                         --expect/--forbid repeatable,
                                         matching is case-insensitive unless
                                         --case-sensitive; --json for the
                                         full report; a failed check prints
                                         its issues and exits 2)
    schema   --schema '{"type": "object", "required": ["name"],
                        "properties": {"name": {"type": "string"}}}'
             --file out.txt             -> valid: 1 field(s) checked, one
                                           pass/fail line per field; the JSON
                                           is extracted from prose/fences
                                           first (argument, --file, or stdin;
                                           --schema-file reads the schema
                                           from a file; --json for the full
                                           report; invalid output exits 2)
    jsonfmt  '{"a": 1}'              -> {"a": 1} (pretty-printed, indent 2)
                                        (--file data.json reads a file, no arg reads stdin;
                                         --minify compacts, --sort-keys orders keys,
                                         --indent 4 changes the indent, --check only validates)
    timestamp 1700000000 --utc       -> 2023-11-14 22:13:20Z
    timestamp "2023-11-14 22:13:20Z" -> 1700000000 (a date string converts back)
    timestamp now                    -> current Unix timestamp (no arg means now)
    password                         -> a random 16-char password (--length 24,
                                        --no-symbols, --no-ambiguous to drop Il1O0)
    urlparse https://example.com/p?a=1 -> scheme/host/port/path/query/fragment lines
                                        (--json for a JSON object)
    lines    a.txt b.txt             -> per-file "lines words chars path" rows + total
                                        (--json for JSON with files + total)
"""

import argparse
import json
import sys

from toolbox import llmtools, systools, texttools


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="toolbox", description="Small, well-tested command-line utilities."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("slugify", help="turn a title into a URL slug")
    p.add_argument("text")

    p = sub.add_parser("snake", help="convert to snake_case")
    p.add_argument("text")

    p = sub.add_parser("camel", help="convert to camelCase")
    p.add_argument("text")
    p.add_argument("--upper", action="store_true", help="PascalCase")

    p = sub.add_parser("b64", help="base64 encode text (or --decode)")
    p.add_argument("text")
    p.add_argument("--decode", action="store_true")

    p = sub.add_parser("hash", help="hash text (default sha256)")
    p.add_argument("text")
    p.add_argument("--algo", default="sha256", choices=["md5", "sha1", "sha256"])

    p = sub.add_parser(
        "extract_json",
        help="extract the first valid JSON object/array from LLM output",
    )
    p.add_argument("text")

    p = sub.add_parser(
        "tokens",
        help="offline token-count estimate for text (CJK 1/char, English ~4 chars/token)",
    )
    p.add_argument("text")
    p.add_argument("--detail", action="store_true", help="print the full breakdown")

    p = sub.add_parser(
        "cosine",
        help="cosine similarity of two vectors (space/comma-separated numbers), "
        "or of two texts with --text",
    )
    p.add_argument("a", help='first vector, e.g. "1 2 3", or first text with --text')
    p.add_argument("b", help='second vector, e.g. "4 5 6", or second text with --text')
    p.add_argument(
        "--text", action="store_true",
        help="compare texts by word frequency instead of numeric vectors",
    )

    p = sub.add_parser(
        "chunk",
        help="split long text into chunks for RAG preprocessing (with overlap)",
    )
    p.add_argument("text")
    p.add_argument("--size", type=int, default=500, help="max chunk size (default 500)")
    p.add_argument("--overlap", type=int, default=0, help="overlap between chunks (default 0)")
    p.add_argument(
        "--by", choices=["chars", "tokens"], default="chars",
        help="chunk unit: chars (exact) or tokens (estimated, word boundaries)",
    )
    p.add_argument("--json", action="store_true", help="print chunks as a JSON list")

    p = sub.add_parser(
        "prompt",
        help="render a prompt template, filling {{variable}} placeholders",
    )
    p.add_argument("template", help='template text, e.g. "You are a {{role}}."')
    p.add_argument(
        "--var",
        dest="vars",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="value for a placeholder (repeatable); "
        "a missing placeholder is an error",
    )
    p.add_argument(
        "--list-vars",
        action="store_true",
        help="print the placeholders the template needs, one per line",
    )

    p = sub.add_parser(
        "redact",
        help="scrub emails, phone numbers and API-key-shaped strings "
        "before text goes into a model",
    )
    p.add_argument("text")
    p.add_argument(
        "--report",
        action="store_true",
        help="print JSON with the scrubbed text and per-kind counts",
    )

    p = sub.add_parser(
        "fit",
        help="truncate text to a token budget, keeping head and tail "
        "with a ... [truncated N tokens] ... marker in the middle",
    )
    p.add_argument("text")
    p.add_argument(
        "--budget",
        type=int,
        default=1000,
        help="max estimated tokens for the result (default 1000)",
    )
    p.add_argument(
        "--head-ratio",
        type=float,
        default=0.5,
        help="fraction of the post-marker room given to the head "
        "(default 0.5)",
    )
    p.add_argument(
        "--report",
        action="store_true",
        help="print JSON with the fitted text and token counts",
    )

    p = sub.add_parser(
        "validate",
        help="check a prompt template: every {{variable}} supplied and "
        "non-empty, no unresolved {{...}}, rendered tokens within "
        "--budget; an invalid prompt exits 2",
    )
    p.add_argument(
        "template_arg",
        nargs="?",
        default=None,
        metavar="TEMPLATE",
        help='template text, e.g. "You are a {{role}}."',
    )
    p.add_argument(
        "--template",
        default=None,
        metavar="TEXT",
        help="template text (alternative to the positional argument)",
    )
    p.add_argument(
        "--var",
        dest="vars",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="value for a placeholder (repeatable)",
    )
    p.add_argument(
        "--vars",
        dest="vars_json",
        default=None,
        metavar="JSON",
        help='values as a JSON object, e.g. \'{"role": "translator"}\' '
        "(--var entries win over --vars)",
    )
    p.add_argument(
        "--budget",
        type=int,
        default=None,
        help="max estimated tokens for the rendered prompt",
    )
    p.add_argument(
        "--json",
        action="store_true",
        help="print the full validation report as JSON",
    )

    p = sub.add_parser(
        "check",
        help="render a prompt template and assert on its content: "
        "every --expect keyword present, no --forbid keyword present; "
        "a failed check exits 2",
    )
    p.add_argument(
        "template_arg",
        nargs="?",
        default=None,
        metavar="TEMPLATE",
        help='template text, e.g. "Answer in JSON: {{question}}"',
    )
    p.add_argument(
        "--template",
        default=None,
        metavar="TEXT",
        help="template text (alternative to the positional argument)",
    )
    p.add_argument(
        "--var",
        dest="vars",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="value for a placeholder (repeatable)",
    )
    p.add_argument(
        "--vars",
        dest="vars_json",
        default=None,
        metavar="JSON",
        help='values as a JSON object, e.g. \'{"question": "hi"}\' '
        "(--var entries win over --vars)",
    )
    p.add_argument(
        "--expect",
        action="append",
        default=[],
        metavar="KEYWORD",
        help="keyword that must appear in the rendered prompt "
        "(repeatable)",
    )
    p.add_argument(
        "--forbid",
        action="append",
        default=[],
        metavar="KEYWORD",
        help="keyword that must not appear in the rendered prompt "
        "(repeatable)",
    )
    p.add_argument(
        "--case-sensitive",
        action="store_true",
        help="match keywords case-sensitively "
        "(default: case-insensitive)",
    )
    p.add_argument(
        "--json",
        action="store_true",
        help="print the full check report as JSON",
    )

    p = sub.add_parser(
        "schema",
        help="validate a model's structured output against a mini "
        "schema (types, required, enum, ranges, lengths); the JSON "
        "is extracted from surrounding prose/fences first; "
        "invalid output exits 2",
    )
    p.add_argument(
        "text",
        nargs="?",
        default=None,
        help="model output text; omit to read stdin",
    )
    p.add_argument(
        "--file",
        metavar="PATH",
        default=None,
        help="read the model output from a file instead of the "
        "argument/stdin",
    )
    p.add_argument(
        "--schema",
        metavar="JSON",
        default=None,
        help="the mini schema as JSON, e.g. "
        '\'{"type": "object", "required": ["name"], '
        '"properties": {"name": {"type": "string"}}}\'',
    )
    p.add_argument(
        "--schema-file",
        metavar="PATH",
        default=None,
        help="read the mini schema JSON from a file",
    )
    p.add_argument(
        "--json",
        action="store_true",
        help="print the full validation report as JSON",
    )

    p = sub.add_parser(
        "jsonfmt",
        help="validate and pretty-print JSON (from an argument, --file, or stdin)",
    )
    p.add_argument(
        "text",
        nargs="?",
        default=None,
        help="JSON text; omit to read stdin",
    )
    p.add_argument(
        "--file",
        metavar="PATH",
        default=None,
        help="read JSON from a file instead of the argument/stdin",
    )
    p.add_argument(
        "--indent",
        type=int,
        default=2,
        help="spaces per level when pretty-printing (default 2)",
    )
    p.add_argument(
        "--minify",
        action="store_true",
        help="compact to one line instead of pretty-printing",
    )
    p.add_argument(
        "--sort-keys",
        action="store_true",
        help="sort object keys alphabetically",
    )
    p.add_argument(
        "--check",
        action="store_true",
        help="only validate, printing 'valid JSON' on success",
    )

    p = sub.add_parser(
        "timestamp",
        help="convert between Unix timestamps and human dates "
        "(no argument, or 'now', prints the current timestamp)",
    )
    p.add_argument(
        "value",
        nargs="?",
        default=None,
        help="a Unix timestamp (prints a date) or a date string "
        "(prints a timestamp); omit, or pass 'now', for the current time",
    )
    p.add_argument(
        "--utc",
        action="store_true",
        help="use UTC instead of local time",
    )
    p.add_argument(
        "--format",
        metavar="FMT",
        default=None,
        help="strftime format for timestamp -> date "
        '(default "%Y-%m-%d %H:%M:%S", UTC adds a Z)',
    )

    p = sub.add_parser(
        "password",
        help="generate a strong random password (secrets module)",
    )
    p.add_argument(
        "--length",
        type=int,
        default=16,
        help="password length (default 16)",
    )
    p.add_argument(
        "--no-symbols",
        action="store_true",
        help="leave symbols out",
    )
    p.add_argument(
        "--no-digits",
        action="store_true",
        help="leave digits out",
    )
    p.add_argument(
        "--no-lower",
        action="store_true",
        help="leave lowercase letters out",
    )
    p.add_argument(
        "--no-upper",
        action="store_true",
        help="leave uppercase letters out",
    )
    p.add_argument(
        "--no-ambiguous",
        action="store_true",
        help="leave easily confused characters out (Il1O0)",
    )

    p = sub.add_parser(
        "urlparse",
        help="break a URL into scheme, host, port, path, query and fragment",
    )
    p.add_argument("url")
    p.add_argument(
        "--json",
        action="store_true",
        help="print the components as a JSON object instead of lines",
    )

    p = sub.add_parser(
        "lines",
        help="count lines / words / chars of one or more text files",
    )
    p.add_argument("paths", nargs="+", metavar="FILE")
    p.add_argument(
        "--json",
        action="store_true",
        help="print JSON with per-file counts and totals",
    )

    return parser


def _read_json_source(args) -> str:
    """Return the input text for jsonfmt/schema: the argument, or
    --file, or stdin with neither. Argument and --file together is
    an error."""
    if args.text is not None and args.file is not None:
        raise ValueError(
            f"{args.command} takes either text or --file, not both"
        )
    if args.file is not None:
        try:
            with open(args.file, encoding="utf-8") as handle:
                return handle.read()
        except OSError as exc:
            raise ValueError(
                f"{args.command} cannot read {args.file!r}: "
                f"{exc.strerror}"
            ) from None
    if args.text is not None:
        return args.text
    return sys.stdin.read()


def _parse_vars(pairs: list) -> dict:
    """Parse ["name=value", ...] into a dict; later values win."""
    variables = {}
    for pair in pairs:
        if "=" not in pair:
            raise ValueError(
                f"--var expects NAME=VALUE, got {pair!r}"
            )
        name, value = pair.split("=", 1)
        name = name.strip()
        if not name.isidentifier():
            raise ValueError(f"--var name must be an identifier, got {name!r}")
        variables[name] = value
    return variables


class InvalidPromptError(ValueError):
    """A validate/check report that failed: the message is the
    formatted report itself, so main() prints it to stdout (not as
    an error line) and still exits 2 for CI gates."""


def _validate_template(args) -> str:
    """Resolve a validate/check template: positional argument or
    --template, exactly one of them."""
    if args.template_arg is not None and args.template is not None:
        raise ValueError(
            f"{args.command} takes either TEMPLATE or --template, not both"
        )
    template = args.template if args.template is not None else args.template_arg
    if template is None:
        raise ValueError(
            f"{args.command} needs a template (TEMPLATE or --template TEXT)"
        )
    return template


def _validate_variables(args) -> dict:
    """Merge a validate/check --vars JSON object with --var
    NAME=VALUE pairs (--var wins, as the more specific spelling)."""
    variables = {}
    if args.vars_json is not None:
        try:
            parsed = json.loads(args.vars_json)
        except json.JSONDecodeError as exc:
            raise ValueError(f"--vars is not valid JSON: {exc.msg}") from None
        if not isinstance(parsed, dict):
            raise ValueError("--vars expects a JSON object of name -> value")
        variables.update(parsed)
    variables.update(_parse_vars(args.vars))
    return variables


def _format_validation(report: dict) -> str:
    """Render a validate_prompt report as plain lines."""
    if report["valid"]:
        line = (
            f"valid: {len(report['variables'])} variable(s), "
            f"{report['tokens']} tokens"
        )
        if report["budget"] is not None:
            line += f" (budget {report['budget']})"
        lines = [line]
    else:
        lines = ["invalid:"] + [f"- {issue}" for issue in report["issues"]]
    if report["unused"]:
        lines.append(
            "warning: unused variable(s): " + ", ".join(report["unused"])
        )
    return "\n".join(lines)


def _load_schema(args) -> dict:
    """Resolve the schema command's mini schema: exactly one of
    --schema JSON or --schema-file PATH, parsed as a JSON object.
    Whether the schema itself is well-formed is llmtools' call."""
    if args.schema is not None and args.schema_file is not None:
        raise ValueError(
            "schema takes either --schema or --schema-file, not both"
        )
    if args.schema_file is not None:
        try:
            with open(args.schema_file, encoding="utf-8") as handle:
                text = handle.read()
        except OSError as exc:
            raise ValueError(
                f"schema cannot read {args.schema_file!r}: "
                f"{exc.strerror}"
            ) from None
    elif args.schema is not None:
        text = args.schema
    else:
        raise ValueError(
            "schema needs a mini schema (--schema JSON or "
            "--schema-file PATH)"
        )
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"--schema is not valid JSON: {exc.msg} "
            f"(line {exc.lineno}, column {exc.colno})"
        ) from None
    if not isinstance(parsed, dict):
        raise ValueError("--schema expects a JSON object")
    return parsed


def _format_schema(report: dict) -> str:
    """Render a validate_output report: a summary line, then one
    pass/fail line per field with its violations."""
    if report["valid"]:
        lines = [f"valid: {report['checked']} field(s) checked"]
    else:
        lines = [
            f"invalid: {len(report['issues'])} issue(s) in "
            f"{report['checked']} field(s) checked"
        ]
    for field in report["fields"]:
        line = f"- {field['status']}: {field['field']}"
        if field["issues"]:
            line += ": " + "; ".join(field["issues"])
        lines.append(line)
    return "\n".join(lines)


def _format_check(report: dict) -> str:
    """Render a check_prompt report as plain lines."""
    if report["passed"]:
        return (
            f"pass: {len(report['variables'])} variable(s), "
            f"{report['tokens']} tokens, "
            f"{len(report['expect'])} expected / "
            f"{len(report['forbid'])} forbidden keyword(s) checked"
        )
    return "\n".join(
        ["fail:"] + [f"- {issue}" for issue in report["issues"]]
    )


def _parse_vector(text: str) -> list:
    """Parse "1 2 3" / "1,2,3" / "1, 2, 3" into a list of floats."""
    parts = text.replace(",", " ").split()
    if not parts:
        raise ValueError("cosine expects a non-empty vector")
    try:
        return [float(part) for part in parts]
    except ValueError:
        raise ValueError(
            f"cosine expects numbers, got {text!r} "
            "(use --text to compare texts)"
        ) from None


def _timestamp_value(value: str | None, utc: bool, fmt: str | None) -> str:
    """Resolve the timestamp command's value: None/'now' -> current time,
    a number -> a date, a date string -> a Unix timestamp."""
    if value is None or value == "now":
        return str(systools.now_timestamp())
    try:
        number = float(value)
    except ValueError:
        return str(int(systools.parse_datetime_to_timestamp(value, utc=utc)))
    try:
        return systools.timestamp_to_iso(number, utc=utc, fmt=fmt)
    except (OverflowError, OSError):
        raise ValueError(f"timestamp out of range: {value!r}") from None


def _format_url_parts(parts: dict) -> str:
    """Render parsed URL components as 'key: value' lines, skipping
    absent values; the query dict is shown as compact JSON."""
    lines = []
    for key in ("scheme", "host", "port", "path", "query", "fragment"):
        value = parts[key]
        if value is None or value == "" or value == {}:
            continue
        if key == "query":
            value = json.dumps(value, ensure_ascii=False)
        lines.append(f"{key}: {value}")
    for key in ("username", "password"):
        if key in parts:
            lines.append(f"{key}: {parts[key]}")
    return "\n".join(lines)


def _format_line_counts(per_file: list, totals: dict) -> str:
    """Render per-file 'lines words chars path' rows (wc style), plus a
    total row when more than one file was counted."""
    rows = [
        f"{entry['lines']} {entry['words']} {entry['chars']} {entry['path']}"
        for entry in per_file
    ]
    if len(per_file) > 1:
        rows.append(
            f"{totals['lines']} {totals['words']} {totals['chars']} total"
        )
    return "\n".join(rows)


def run(argv: list[str] | None = None) -> str:
    args = build_parser().parse_args(argv)
    if args.command == "slugify":
        return texttools.slugify(args.text)
    if args.command == "snake":
        return texttools.to_snake_case(args.text)
    if args.command == "camel":
        return texttools.to_camel_case(args.text, upper_first=args.upper)
    if args.command == "b64":
        return texttools.b64_decode(args.text) if args.decode else texttools.b64_encode(args.text)
    if args.command == "hash":
        return texttools.hash_text(args.text, args.algo)
    if args.command == "extract_json":
        return json.dumps(
            llmtools.extract_json(args.text), ensure_ascii=False, indent=2
        )
    if args.command == "tokens":
        if args.detail:
            return json.dumps(
                llmtools.token_breakdown(args.text), ensure_ascii=False, indent=2
            )
        return str(llmtools.estimate_tokens(args.text))
    if args.command == "cosine":
        if args.text:
            score = llmtools.text_cosine_similarity(args.a, args.b)
        else:
            score = llmtools.cosine_similarity(
                _parse_vector(args.a), _parse_vector(args.b)
            )
        return f"{score:.4f}"
    if args.command == "chunk":
        chunks = llmtools.chunk_text(
            args.text, args.size, overlap=args.overlap, by=args.by
        )
        if args.json:
            return json.dumps(chunks, ensure_ascii=False, indent=2)
        return "\n---\n".join(chunks)
    if args.command == "prompt":
        if args.list_vars:
            return "\n".join(llmtools.list_prompt_variables(args.template))
        return llmtools.render_prompt(
            args.template, _parse_vars(args.vars)
        )
    if args.command == "redact":
        if args.report:
            return json.dumps(
                llmtools.redact_report(args.text), ensure_ascii=False, indent=2
            )
        return llmtools.redact(args.text)
    if args.command == "fit":
        if args.report:
            return json.dumps(
                llmtools.fit_report(
                    args.text, args.budget, head_ratio=args.head_ratio
                ),
                ensure_ascii=False,
                indent=2,
            )
        return llmtools.fit_text(
            args.text, args.budget, head_ratio=args.head_ratio
        )
    if args.command == "validate":
        report = llmtools.validate_prompt(
            _validate_template(args),
            _validate_variables(args),
            budget=args.budget,
        )
        if args.json:
            output = json.dumps(report, ensure_ascii=False, indent=2)
        else:
            output = _format_validation(report)
        if not report["valid"]:
            raise InvalidPromptError(output)
        return output
    if args.command == "check":
        report = llmtools.check_prompt(
            _validate_template(args),
            _validate_variables(args),
            expect=args.expect,
            forbid=args.forbid,
            case_sensitive=args.case_sensitive,
        )
        if args.json:
            output = json.dumps(report, ensure_ascii=False, indent=2)
        else:
            output = _format_check(report)
        if not report["passed"]:
            raise InvalidPromptError(output)
        return output
    if args.command == "schema":
        report = llmtools.validate_output(
            _read_json_source(args), _load_schema(args)
        )
        if args.json:
            output = json.dumps(report, ensure_ascii=False, indent=2)
        else:
            output = _format_schema(report)
        if not report["valid"]:
            raise InvalidPromptError(output)
        return output
    if args.command == "jsonfmt":
        text = _read_json_source(args)
        if args.check:
            texttools.format_json(text)  # raises ValueError on bad input
            return "valid JSON"
        return texttools.format_json(
            text,
            indent=args.indent,
            sort_keys=args.sort_keys,
            minify=args.minify,
        )
    if args.command == "timestamp":
        return _timestamp_value(args.value, utc=args.utc, fmt=args.format)
    if args.command == "password":
        return systools.generate_password(
            length=args.length,
            symbols=not args.no_symbols,
            digits=not args.no_digits,
            lowercase=not args.no_lower,
            uppercase=not args.no_upper,
            exclude_ambiguous=args.no_ambiguous,
        )
    if args.command == "urlparse":
        parts = systools.parse_url(args.url)
        if args.json:
            return json.dumps(parts, ensure_ascii=False, indent=2)
        return _format_url_parts(parts)
    if args.command == "lines":
        per_file, totals = systools.count_files(args.paths)
        if args.json:
            return json.dumps(
                {"files": per_file, "total": totals},
                ensure_ascii=False,
                indent=2,
            )
        return _format_line_counts(per_file, totals)
    raise AssertionError(f"unhandled command: {args.command}")


def main() -> None:
    try:
        print(run(sys.argv[1:]))
    except InvalidPromptError as exc:
        # The report is the output, not an error line -- but the
        # exit code still says the prompt failed validation.
        print(exc)
        raise SystemExit(2) from None
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2) from None


if __name__ == "__main__":
    main()
