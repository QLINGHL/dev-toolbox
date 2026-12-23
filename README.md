# dev-toolbox

A growing collection of small, well-tested Python command-line utilities.
Pure standard library — no dependencies, works anywhere Python 3.10+ runs.
One new tool at a time, each with tests.

## Usage

```bash
python -m toolbox slugify "Hello World!"        # hello-world
python -m toolbox snake "helloWorld-foo bar"    # hello_world_foo_bar
python -m toolbox camel "hello_world"           # helloWorld
python -m toolbox camel "hello_world" --upper   # HelloWorld
python -m toolbox b64 "hello"                   # aGVsbG8=
python -m toolbox b64 "aGVsbG8=" --decode       # hello
python -m toolbox hash "hello"                  # sha256 hex digest
python -m toolbox hash "hello" --algo md5
python -m toolbox extract_json 'Here: {"a": 1}'  # {"a": 1} (pretty-printed)
python -m toolbox tokens "hello world"          # 4 (offline estimate)
python -m toolbox tokens "hello 你好" --detail  # breakdown: CJK chars, words, symbols
python -m toolbox chunk "long text ..." --size 500 --overlap 50 --by tokens
# chunks separated by a --- line (--json for a JSON list)
python -m toolbox cosine "1 2 3" "4 5 6"      # 0.9746 (embedding-style vector similarity)
python -m toolbox cosine "hello world" "hello there" --text  # 0.5000 (word-frequency similarity)
python -m toolbox prompt "You are a {{role}}." --var role=translator  # You are a translator.
python -m toolbox prompt "{{role}}: {{text}}" --list-vars  # role / text (one per line)
python -m toolbox redact "mail liu@example.com or call 13812345678"  # mail [EMAIL] or call [PHONE]
python -m toolbox redact "key sk-abcdefghij1234567890" --report  # JSON: scrubbed text + counts
python -m toolbox fit "long text ..." --budget 100  # head ... [truncated N tokens] ... tail
python -m toolbox fit "long text ..." --budget 100 --report  # JSON: fitted text + token counts
python -m toolbox validate "You are a {{role}}." --var role=translator --budget 100  # valid: 1 variable(s), 7 tokens (budget 100)
python -m toolbox validate --template "Hi {{name}}" --vars '{"name": "Li"}' --json  # full report as JSON; invalid prompts exit 2
python -m toolbox check "Answer in JSON: {{q}}" --var q=hi --expect JSON --forbid XML  # pass: 1 variable(s), 6 tokens, ...
python -m toolbox check --template "Hi {{name}}" --vars '{"name": "Li"}' --expect Li --json  # full report as JSON; a failed check exits 2
python -m toolbox schema --schema '{"type": "object", "required": ["name", "age"], "properties": {"name": {"type": "string", "min_length": 1}, "age": {"type": "integer", "minimum": 0, "maximum": 150}}}' --file out.txt  # valid: N field(s) checked + one pass/fail line per field
echo '{"name": "Li", "age": 30}' | python -m toolbox schema --schema-file schema.json --json  # full report as JSON; invalid output exits 2
python -m toolbox jsonfmt '{"b": 2, "a": 1}'  # pretty-printed, indent 2
echo '{"a": 1}' | python -m toolbox jsonfmt  # reads stdin when no argument
python -m toolbox jsonfmt --file data.json --minify  # compact to one line
python -m toolbox jsonfmt '{"b": 2, "a": 1}' --sort-keys  # keys in alphabetical order
python -m toolbox jsonfmt '{"a": 1}' --check  # valid JSON (invalid input is an error naming line/column)
python -m toolbox timestamp 1700000000 --utc  # 2023-11-14 22:13:20Z
python -m toolbox timestamp "2023-11-14 22:13:20Z"  # 1700000000
python -m toolbox timestamp now  # current Unix timestamp (no argument means now)
python -m toolbox password  # a random 16-char password (mixes cases, digits, symbols)
python -m toolbox password --length 24 --no-symbols --no-ambiguous
python -m toolbox urlparse "https://user@example.com:8080/p?a=1#x"  # scheme/host/port/path/query/fragment lines
python -m toolbox urlparse "https://example.com/p?a=1" --json  # the same as a JSON object
python -m toolbox lines a.txt b.txt  # per-file "lines words chars path" rows + total
python -m toolbox lines a.txt --json  # JSON with files + total
```

Or import the functions directly:

```python
from toolbox import texttools
texttools.slugify("My First Post")   # 'my-first-post'
```

## Tools

| Command | What it does |
|---|---|
| `slugify` | Title → URL slug (keeps Unicode letters, e.g. CJK) |
| `snake` | camelCase / PascalCase / kebab-case → snake_case |
| `camel` | snake_case / kebab-case → camelCase or PascalCase |
| `b64` | Base64 encode / decode UTF-8 text |
| `hash` | md5 / sha1 / sha256 hex digest of a text |
| `extract_json` | First valid JSON object/array from LLM output (handles ```json fences and surrounding prose) |
| `tokens` | Offline token-count estimate: CJK 1 token/char, English ~4 chars/token, punctuation 1/symbol (`--detail` shows the breakdown) |
| `chunk` | Split long text into chunks for RAG preprocessing: `--size` / `--overlap`, `--by chars` (exact) or `--by tokens` (word boundaries, never splits a word) |
| `cosine` | Cosine similarity of two vectors (`"1 2 3"` vs `"4 5 6"`); `--text` compares two texts by word frequency (ASCII words lowercased, each CJK char a token) |
| `prompt` | Render a prompt template: fill `{{variable}}` placeholders with `--var name=value` (repeatable); a missing variable is an error naming every missing name; `--list-vars` prints the placeholders a template needs |
| `redact` | Scrub a text before it goes into a model: emails → `[EMAIL]`, Chinese mobiles (11 digits, optional `+86`, 3-4-4 spacing) → `[PHONE]`, API-key shapes (`sk-`/`sk-proj-`, `ghp_`/`github_pat_`, `AKIA...`, `xox[baprs]-`, `api_key=`/`secret:`/`token=` values) → `[API_KEY]`; `--report` prints JSON with the scrubbed text and per-kind counts. Conservative: any 11-digit `1[3-9]` run counts as a phone; dates, versions and plain numbers are left alone |
| `fit` | Truncate a long text to a token budget so it fits a context window: keeps the head and the tail, folds the middle behind a `... [truncated N tokens] ...` marker (N = tokens cut, marker cost counted in the budget), never splits a word or a CJK character; `--budget` (default 1000), `--head-ratio` (default 0.5) shifts room between head and tail, `--report` prints JSON with the fitted text and token counts. Text that already fits is returned unchanged |
| `validate` | Pre-flight check for a prompt template before it goes to a model: every `{{variable}}` supplied and non-empty, no unresolved `{{...}}` after rendering (malformed placeholders like `{{not-a-name}}`, a bare `{{`/`}}`, and placeholders inside a value all count), and the rendered prompt within `--budget` estimated tokens. Values come from `--var name=value` (repeatable) and/or `--vars '{...}'` JSON (`--var` wins); the template is the argument or `--template TEXT`. Prints `valid: N variable(s), M tokens (budget B)`, or every issue at once (`missing` / `empty` / `unresolved` / over budget, with a `fit` truncation report in `--json` when over budget); unused variables warn without failing. An invalid prompt exits 2, so it works as a CI gate |
| `check` | Content assertions for a rendered prompt template -- the regression test counterpart to `validate`: renders the template (values from `--var name=value`, repeatable, and/or `--vars '{...}'` JSON with `--var` winning; template as the argument or `--template TEXT`) and asserts every `--expect KEYWORD` (repeatable) is present and no `--forbid KEYWORD` (repeatable) is. Matching is substring (CJK keywords and phrases work) and case-insensitive unless `--case-sensitive`; a keyword in both lists is contradictory and never passes. Prints `pass: N variable(s), M tokens, E expected / F forbidden keyword(s) checked`, or `fail:` with the missing expected keywords and the forbidden keywords found (a missing variable fails with the variable named, since nothing can be rendered); `--json` prints the full report including the rendered prompt and its token count. A failed check exits 2, so it works as a CI gate |
| `schema` | Validate a model's structured output against a mini schema -- the output-side counterpart to `validate`/`check`: the JSON payload is extracted from surrounding prose or a ```json fence first (argument, `--file`, or stdin), then checked field by field against `--schema '{...}'` (or `--schema-file`): `type` (`string`/`integer`/`number`/`boolean`/`object`/`array`/`null`/`any`, or a list like `["string", "null"]`; an integer counts as a number, a boolean never does), `required`, `enum`, inclusive `minimum`/`maximum`, `min_length`/`max_length` (characters), nested `properties`, array `items` with `min_items`/`max_items`, and `additional_properties: false` to reject unnamed fields. Every violation is reported at once, one `pass`/`fail` line per field (dotted paths for nesting, `tags[0]` for items, a container fails when a child does); `--json` prints the full report including the extracted data. Text with no valid JSON is a failed report, not a crash; a malformed schema (unknown key/type, a rule that cannot apply to the declared type, inverted bounds) is an error naming the spot. Invalid output exits 2, so it works as a CI gate |
| `jsonfmt` | Validate and pretty-print JSON from an argument, a `--file`, or stdin (no argument): default indent 2, `--indent N` changes it, `--minify` compacts to one line, `--sort-keys` orders keys alphabetically, `--check` only validates (prints `valid JSON`); non-ASCII text (e.g. CJK) is kept as-is. Invalid JSON is an error naming the exact line and column; a bad file path is an error too. Exit code 2 on error |
| `timestamp` | Convert between Unix timestamps and human dates: a number prints a date (`--utc` for UTC, `--format` for a strftime format), a date string (ISO 8601, `YYYY/MM/DD HH:MM:SS`, `02 Jan 2024`) prints a timestamp, `now` or no argument prints the current timestamp; a date with an explicit timezone offset is honoured, a naive one is read as local time (or UTC with `--utc`) |
| `password` | Generate a strong random password with the `secrets` module: default 16 characters mixing lowercase, uppercase, digits and symbols (at least one of each enabled class); `--length N` changes the length, `--no-symbols` / `--no-digits` / `--no-lower` / `--no-upper` drop a class, `--no-ambiguous` drops easily confused characters (`Il1O0`) |
| `urlparse` | Break a URL into its components: prints `scheme` / `host` / `port` / `path` / `query` / `fragment` lines (plus `username` / `password` when present; a repeated query key becomes a list), or the same as a JSON object with `--json`; a URL without a scheme or host is an error |
| `lines` | Count lines / words / chars of one or more text files, `wc`-style: one `lines words chars path` row per file plus a `total` row when there are several, or JSON (`files` + `total`) with `--json`; a missing or non-UTF-8 file is an error |

## Tests

```bash
python tests/test_texttools.py   # no dependencies
pytest tests/                    # or with pytest
```

## License

MIT
