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
    jsonfmt  '{"a": 1}'              -> {"a": 1} (pretty-printed, indent 2)
                                        (--file data.json reads a file, no arg reads stdin;
                                         --minify compacts, --sort-keys orders keys,
                                         --indent 4 changes the indent, --check only validates)
"""

import argparse
import json
import sys

from toolbox import llmtools, texttools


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

    return parser


def _read_json_source(args) -> str:
    """Return the JSON text for jsonfmt: --file wins over the argument,
    and with neither, stdin is read. Argument and --file together is an error."""
    if args.text is not None and args.file is not None:
        raise ValueError("jsonfmt takes either JSON text or --file, not both")
    if args.file is not None:
        try:
            with open(args.file, encoding="utf-8") as handle:
                return handle.read()
        except OSError as exc:
            raise ValueError(f"jsonfmt cannot read {args.file!r}: {exc.strerror}") from None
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
    raise AssertionError(f"unhandled command: {args.command}")


def main() -> None:
    try:
        print(run(sys.argv[1:]))
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2) from None


if __name__ == "__main__":
    main()
