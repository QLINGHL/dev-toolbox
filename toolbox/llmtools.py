"""LLM-oriented utilities. Pure standard library.

``extract_json`` is the workhorse for post-processing model output: models
rarely return bare JSON. They wrap it in prose, in a ```json fenced block,
or both, and they sometimes include a stray, invalid brace before the real
payload. This module returns the first *valid* JSON object or array found,
skipping anything that does not parse.

``estimate_tokens`` is an offline, tokenizer-free estimate for budgeting
prompt / context size before calling a model. It is a heuristic, not a
tokenizer: real tokenizers (BPE and friends) split words differently, so
treat the number as a planning estimate, not an exact count.

``chunk_text`` splits long text for RAG preprocessing: by characters
(exact sizes, for fixed-window splitting) or by estimated tokens
(word-boundary chunks that fit a context budget), with an overlap so a
sentence straddling a boundary is not lost from either side.

``cosine_similarity`` compares two vectors -- the core operation behind
embedding search in RAG: rank candidate chunks by their cosine
similarity to the query embedding. ``text_cosine_similarity`` is the
same idea without embeddings: word-frequency vectors, so two texts can
be compared offline (e.g. to check whether a retrieved chunk is a
near-duplicate of the query, or to rank chunks by keyword overlap).

``render_prompt`` fills ``{{variable}}`` placeholders in a prompt
template -- the step that turns a stored template into the exact text
sent to a model. It fails loudly on a missing variable instead of
silently sending a half-filled prompt, and
``list_prompt_variables`` reports which variables a template needs.

``redact`` scrubs text before it goes into a model: email addresses,
Chinese mobile numbers, and API-key-shaped strings are replaced with
``[EMAIL]`` / ``[PHONE]`` / ``[API_KEY]`` placeholders. It is a
conservative scrubber, not a validator: it does not check whether a
key is real and never touches the network. ``redact_report`` does the
same and also returns how many of each kind were found.

``fit_text`` truncates a long text to a token budget so it fits a
model's context window: it keeps the head and the tail, folds the
middle away behind a ``... [truncated N tokens] ...`` marker, and
never returns more tokens than the budget allows. ``fit_report``
does the same and also returns the token counts.

``validate_prompt`` is the pre-flight check for a stored template:
every ``{{variable}}`` has a non-empty value, no ``{{...}}`` is left
unresolved after rendering (including malformed placeholders and
placeholders smuggled in through a value), and the rendered prompt
fits a token budget. It reports instead of raising, so a caller can
show every problem at once; when the prompt is over budget the
report carries a ``fit_report`` showing how it could be truncated.

``check_prompt`` is the content counterpart: it renders the template
and asserts that expected keywords are present and forbidden ones
are absent -- a cheap regression test for a stored prompt, so an
edit that drops the output-format instruction (or lets a banned
phrase back in) fails loudly instead of reaching the model.

``validate_schema`` checks the model's structured output itself
against a mini schema (field types, ``required``, ``enum``, numeric
ranges, string lengths, nested objects and array items), reporting
pass/fail per field with every violation at once -- the gate between
"the model returned something JSON-shaped" and "the rest of the
program can trust it". ``validate_output`` runs ``extract_json``
first, so prose or a ```json fence around the payload is fine.
"""

import json
import math
import re

_FENCE_RE = re.compile(r"```[^\n`]*\n?(.*?)```", re.DOTALL)
_DECODER = json.JSONDecoder()
# CJK Unified Ideographs and common CJK-adjacent blocks.
_CJK_RE = re.compile(
    r"[\u2e80-\u9fff\uac00-\ud7af\uf900-\ufaff\U00020000-\U0002ffff]"
)
_WORD_RE = re.compile(r"[A-Za-z0-9_]+")
# {{name}} placeholders, with optional whitespace inside the braces.
# Names are Python-identifier style so a template cannot smuggle in
# attribute access or expressions -- it is plain substitution, not eval.
_PLACEHOLDER_RE = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}")

# Patterns for redact(): order matters -- key=value pairs first (the
# key name is kept, only the value is scrubbed), then known key shapes,
# then email, then phone. Phone runs last so an email's digits or a
# key's digits are never mistaken for a phone number.
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
# Chinese mobile: 11 digits starting 1[3-9], with an optional +86
# (or bare 86) prefix and optional spaces/hyphens in 3-4-4 grouping.
# The lookarounds keep it from firing inside a longer digit run, so
# dates (2026-11-24), versions (1.2.3) and ordinary numbers are safe.
_PHONE_RE = re.compile(
    r"(?<!\d)(?:\+?86[ -]?)?1[3-9]\d[ -]?\d{4}[ -]?\d{4}(?!\d)"
)
# Known API-key shapes: OpenAI (sk- / sk-proj-), GitHub classic and
# fine-grained PATs, AWS access keys, Slack tokens.
_API_KEY_RES = [
    re.compile(r"sk-(?:proj-)?[A-Za-z0-9_-]{16,}"),
    re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"xox[baprs]-[A-Za-z0-9-]{10,}"),
]
# "api_key=..." / "secret: ..." / "token=..." -- keep the key name and
# the separator, scrub only the value (quoted or bare, up to whitespace
# or a , / ; delimiter).
_KEY_VALUE_RE = re.compile(
    r"\b(api_key|secret|token)\b(\s*[:=]\s*)"
    r"(?:\"[^\"]*\"|'[^']*'|[^\s,;]+)",
    re.IGNORECASE,
)


def _scan_text(text: str):
    """Return the first valid JSON object/array in ``text``, else None."""
    i = 0
    while i < len(text):
        if text[i] in "{[":
            try:
                value, _end = _DECODER.raw_decode(text, i)
            except json.JSONDecodeError:
                i += 1
                continue
            if isinstance(value, (dict, list)):
                return value
            i += 1
        else:
            i += 1
    return None


def _extract_from_fence(content: str):
    """Extract JSON from inside one fenced block, else None."""
    stripped = content.strip()
    if stripped and stripped[0] in "{[":
        try:
            value = json.loads(stripped)
        except json.JSONDecodeError:
            pass
        else:
            if isinstance(value, (dict, list)):
                return value
    # Fence may carry a lead-in ("Here you go: {...}") before the JSON.
    return _scan_text(content)


def extract_json(text: str):
    """Extract the first valid JSON object or array from LLM output.

    Handles, in document order:
      * bare JSON (``{"a": 1}`` or ``[1, 2]``),
      * a ```json (or plain ```) fenced block,
      * prose mixed around the JSON ("Sure! Here it is: {...} Hope that helps"),
      * an invalid brace earlier in the text (skipped, scanning continues),
      * braces inside JSON strings (handled by the real JSON parser).

    Raises:
        ValueError: if no valid JSON object or array is found.
        TypeError: if ``text`` is not a string.
    """
    if not isinstance(text, str):
        raise TypeError(f"extract_json expects str, got {type(text).__name__}")
    fences = list(_FENCE_RE.finditer(text))
    fence_by_start = {m.start(): m for m in fences}

    i = 0
    while i < len(text):
        if i in fence_by_start:
            match = fence_by_start[i]
            value = _extract_from_fence(match.group(1))
            if value is not None:
                return value
            i = match.end()
            continue
        if text[i] in "{[":
            try:
                value, end = _DECODER.raw_decode(text, i)
            except json.JSONDecodeError:
                i += 1
                continue
            if isinstance(value, (dict, list)):
                return value
            i = end
            continue
        i += 1

    raise ValueError("no valid JSON object or array found in text")


def token_breakdown(text: str) -> dict:
    """Break an offline token estimate down by character class.

    Model (documented, deliberately simple):
      * each CJK character counts as 1 token -- CJK text is dense and
        most tokenizers spend roughly one token per character;
      * each ASCII word (letters/digits/underscore) counts as
        ``ceil(len(word) / 4)`` tokens, at least 1 -- the common
        "about 4 characters per English token" rule of thumb;
      * every other non-whitespace character (punctuation, emoji,
        symbols) counts as 1 token;
      * whitespace counts as 0.

    Returns a dict with ``cjk_chars``, ``ascii_words``,
    ``word_tokens``, ``symbols``, and ``total``. ``total`` is
    ``cjk_chars + word_tokens + symbols``.

    Raises:
        TypeError: if ``text`` is not a string.
    """
    if not isinstance(text, str):
        raise TypeError(f"token_breakdown expects str, got {type(text).__name__}")
    cjk_chars = len(_CJK_RE.findall(text))
    words = _WORD_RE.findall(text)
    word_tokens = sum(max(1, math.ceil(len(word) / 4)) for word in words)
    # Characters that are neither whitespace, CJK, nor part of an ASCII word.
    symbols = sum(
        1
        for ch in text
        if not ch.isspace() and not _CJK_RE.match(ch) and not re.match(r"[A-Za-z0-9_]", ch)
    )
    return {
        "cjk_chars": cjk_chars,
        "ascii_words": len(words),
        "word_tokens": word_tokens,
        "symbols": symbols,
        "total": cjk_chars + word_tokens + symbols,
    }


def estimate_tokens(text: str) -> int:
    """Estimate how many tokens ``text`` would cost, offline.

    This is the ``total`` from :func:`token_breakdown`. It is a
    budgeting heuristic, not a real tokenizer count: use it to decide
    whether a prompt fits a context window or to compare two prompts,
    not to predict an exact API bill.

    Raises:
        TypeError: if ``text`` is not a string.
    """
    return token_breakdown(text)["total"]


def chunk_text(text: str, size: int, overlap: int = 0, by: str = "chars") -> list:
    """Split ``text`` into chunks of at most ``size`` units, with overlap.

    Args:
        text: the text to split.
        size: maximum chunk size, in characters (``by="chars"``) or in
            estimated tokens (``by="tokens"``, see :func:`estimate_tokens`).
        overlap: units shared between consecutive chunks (0 = no overlap).
            Must be smaller than ``size``.
        by: ``"chars"`` or ``"tokens"``.

    Behaviour:
      * ``by="chars"``: exact sliding window over characters; the last
        chunk may be shorter than ``size``.
      * ``by="tokens"``: chunks are built word by word (whitespace
        separated, rejoined with single spaces) so words are never split;
        a single word that alone exceeds ``size`` becomes its own chunk.
        The overlap carries trailing whole words worth at most
        ``overlap`` estimated tokens into the next chunk. Overlap never
        re-emits a whole chunk: progress is at least one word per chunk,
        so chunking always terminates.
      * Empty (or whitespace-only, for ``by="tokens"``) text returns ``[]``.

    Raises:
        TypeError: if ``text`` is not a string, or ``size``/``overlap``
            are not integers.
        ValueError: if ``size`` < 1, ``overlap`` < 0, ``overlap`` >=
            ``size``, or ``by`` is neither ``"chars"`` nor ``"tokens"``.
    """
    if not isinstance(text, str):
        raise TypeError(f"chunk_text expects str, got {type(text).__name__}")
    if isinstance(size, bool) or not isinstance(size, int):
        raise TypeError(f"chunk_text size expects int, got {type(size).__name__}")
    if isinstance(overlap, bool) or not isinstance(overlap, int):
        raise TypeError(
            f"chunk_text overlap expects int, got {type(overlap).__name__}"
        )
    if size < 1:
        raise ValueError(f"chunk_text size must be >= 1, got {size}")
    if overlap < 0:
        raise ValueError(f"chunk_text overlap must be >= 0, got {overlap}")
    if overlap >= size:
        raise ValueError(
            f"chunk_text overlap ({overlap}) must be smaller than size ({size})"
        )
    if by not in ("chars", "tokens"):
        raise ValueError(f"chunk_text by must be 'chars' or 'tokens', got {by!r}")

    if by == "chars":
        if not text:
            return []
        step = size - overlap
        return [text[i : i + size] for i in range(0, len(text), step)]

    words = text.split()
    if not words:
        return []
    chunks = []
    start = 0
    while start < len(words):
        end = start
        total = 0
        while end < len(words):
            word_tokens = estimate_tokens(words[end])
            if total > 0 and total + word_tokens > size:
                break
            total += word_tokens
            end += 1
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        if overlap == 0:
            start = end
            continue
        back = end
        back_tokens = 0
        while back > start:
            word_tokens = estimate_tokens(words[back - 1])
            if back_tokens + word_tokens > overlap:
                break
            back_tokens += word_tokens
            back -= 1
        # Guarantee progress: never restart at the same word.
        start = back if back > start else start + 1
    return chunks


def cosine_similarity(a, b) -> float:
    """Cosine similarity between two numeric vectors.

    ``dot(a, b) / (|a| * |b|)`` -- 1.0 means the vectors point the same
    way, 0.0 means they are orthogonal, -1.0 means opposite. Magnitude
    does not matter: ``[1, 2]`` and ``[2, 4]`` score 1.0, which is why
    embedding search ranks by cosine rather than by distance.

    Args:
        a, b: sequences of numbers (lists, tuples, ...) of equal length.

    Raises:
        TypeError: if either input is not a sequence of numbers, or an
            element is not a real number (bool counts as non-numeric here).
        ValueError: if the vectors are empty, have different lengths,
            or either one is the zero vector (similarity is undefined --
            there is no direction to compare).
    """
    for name, vec in (("a", a), ("b", b)):
        if isinstance(vec, (str, bytes)) or not hasattr(vec, "__iter__"):
            raise TypeError(
                f"cosine_similarity {name} expects a sequence of numbers, "
                f"got {type(vec).__name__}"
            )
        for element in vec:
            if isinstance(element, bool) or not isinstance(
                element, (int, float)
            ):
                raise TypeError(
                    f"cosine_similarity {name} expects numbers, "
                    f"got {type(element).__name__}"
                )
    a = list(a)
    b = list(b)
    if not a or not b:
        raise ValueError("cosine_similarity expects non-empty vectors")
    if len(a) != len(b):
        raise ValueError(
            f"cosine_similarity vectors must have equal length, "
            f"got {len(a)} and {len(b)}"
        )
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        raise ValueError(
            "cosine_similarity is undefined for the zero vector"
        )
    return dot / (norm_a * norm_b)


def _text_tokens(text: str) -> list:
    """Tokens for the word-frequency vector: lowercased ASCII words plus
    each CJK character as its own token (CJK has no word boundaries)."""
    tokens = [word.lower() for word in _WORD_RE.findall(text)]
    tokens.extend(_CJK_RE.findall(text))
    return tokens


def text_cosine_similarity(a: str, b: str) -> float:
    """Cosine similarity between two texts, via word-frequency vectors.

    Each text becomes a bag-of-words vector (ASCII words lowercased,
    each CJK character its own token; punctuation and whitespace are
    ignored), then :func:`cosine_similarity` compares the vectors. The
    result is in [0.0, 1.0]: 1.0 for identical word multisets (order
    does not matter), 0.0 when the texts share no word.

    Use it offline to compare a query with a candidate chunk, or to
    spot near-duplicate chunks before indexing them. For semantic
    similarity (same meaning, different words) use real embeddings --
    this only sees shared words.

    Raises:
        TypeError: if either input is not a string.
        ValueError: if either text has no tokens (empty, or only
            punctuation/whitespace) -- the zero vector has no direction.
    """
    if not isinstance(a, str):
        raise TypeError(f"text_cosine_similarity expects str, got {type(a).__name__}")
    if not isinstance(b, str):
        raise TypeError(f"text_cosine_similarity expects str, got {type(b).__name__}")
    freq_a: dict = {}
    for token in _text_tokens(a):
        freq_a[token] = freq_a.get(token, 0) + 1
    freq_b: dict = {}
    for token in _text_tokens(b):
        freq_b[token] = freq_b.get(token, 0) + 1
    if not freq_a or not freq_b:
        raise ValueError(
            "text_cosine_similarity expects texts with at least one word"
        )
    keys = set(freq_a) | set(freq_b)
    return cosine_similarity(
        [freq_a.get(k, 0) for k in keys], [freq_b.get(k, 0) for k in keys]
    )


def list_prompt_variables(template: str) -> list:
    """Return the placeholder names in ``template``, in first-appearance
    order, deduplicated.

    Only well-formed ``{{name}}`` placeholders count (names are
    identifier-style, optional whitespace inside the braces is allowed).
    Text that merely looks like a placeholder -- ``{{`` with no closing
    ``}}``, or ``{{not-a-name}}`` -- is literal text and is not listed.

    Raises:
        TypeError: if ``template`` is not a string.
    """
    if not isinstance(template, str):
        raise TypeError(
            f"list_prompt_variables expects str, got {type(template).__name__}"
        )
    seen = []
    for match in _PLACEHOLDER_RE.finditer(template):
        name = match.group(1)
        if name not in seen:
            seen.append(name)
    return seen


def render_prompt(template: str, variables=None) -> str:
    """Render a prompt template by filling ``{{variable}}`` placeholders.

    Args:
        template: the template text, e.g.
            ``"You are a {{role}}. Summarise this {{language}} text: {{text}}"``.
        variables: a mapping from placeholder name to value. Values are
            converted with ``str()``; a missing key is an error, not a
            silent empty string. ``None`` is treated as an empty mapping
            (so a template with no placeholders renders as-is).

    Behaviour:
      * ``{{ name }}`` (whitespace inside the braces) works the same as
        ``{{name}}``; the same placeholder may appear several times.
      * Text that is not a well-formed placeholder -- an unmatched
        ``{{``, or ``{{not-a-name}}`` -- is left untouched, so literal
        braces in the prompt survive rendering.

    Raises:
        TypeError: if ``template`` is not a string, or ``variables``
            is not a mapping.
        ValueError: if any placeholder has no value in ``variables``;
            the message names every missing variable, so the caller can
            fix them all in one pass instead of one at a time.
    """
    if not isinstance(template, str):
        raise TypeError(f"render_prompt expects str, got {type(template).__name__}")
    if variables is None:
        variables = {}
    if not isinstance(variables, dict) and not hasattr(variables, "keys"):
        raise TypeError(
            f"render_prompt variables expects a mapping, "
            f"got {type(variables).__name__}"
        )
    missing = [
        name for name in list_prompt_variables(template) if name not in variables
    ]
    if missing:
        raise ValueError(
            "render_prompt missing variable(s): " + ", ".join(missing)
        )
    return _PLACEHOLDER_RE.sub(
        lambda match: str(variables[match.group(1)]), template
    )


def redact_report(text: str) -> dict:
    """Scrub sensitive-looking strings from ``text`` and report counts.

    Returns ``{"text": <scrubbed text>, "counts": {"email": n,
    "phone": n, "api_key": n}}``. Placeholders are fixed:
    ``[EMAIL]`` / ``[PHONE]`` / ``[API_KEY]``.

    What is scrubbed, in order:
      * ``api_key`` / ``secret`` / ``token`` followed by ``:`` or ``=``
        -- the key name and separator are kept, only the value is
        replaced (``api_key=abc`` becomes ``api_key=[API_KEY]``);
      * API-key-shaped strings: OpenAI ``sk-`` (including
        ``sk-proj-``), GitHub ``ghp_``/``gho_``/``ghu_``/``ghs_``/
        ``ghr_``/``github_pat_``, AWS ``AKIA...``, Slack ``xox[baprs]-``;
      * email addresses (``name@host.tld``);
      * Chinese mobile numbers: 11 digits starting ``1[3-9]``, with an
        optional ``+86`` prefix and optional spaces/hyphens in 3-4-4
        grouping (``13812345678``, ``+86 138 1234 5678``).

    Deliberately conservative: any 11-digit ``1[3-9]``-starting run is
    treated as a phone number, even if it is really an order number --
    for a pre-model scrubber a false positive is cheaper than a leak.
    Left untouched: dates (``2026-11-24``), versions (``v1.2.3``),
    ordinary numbers, URL hostnames. Keys are never validated and
    nothing is sent anywhere.

    Raises:
        TypeError: if ``text`` is not a string.
    """
    if not isinstance(text, str):
        raise TypeError(f"redact_report expects str, got {type(text).__name__}")
    counts = {"email": 0, "phone": 0, "api_key": 0}

    def _scrub_key_value(match):
        counts["api_key"] += 1
        return f"{match.group(1)}{match.group(2)}[API_KEY]"

    text = _KEY_VALUE_RE.sub(_scrub_key_value, text)
    for pattern in _API_KEY_RES:
        text, n = pattern.subn("[API_KEY]", text)
        counts["api_key"] += n
    text, n = _EMAIL_RE.subn("[EMAIL]", text)
    counts["email"] += n
    text, n = _PHONE_RE.subn("[PHONE]", text)
    counts["phone"] += n
    return {"text": text, "counts": counts}


def redact(text: str) -> str:
    """Scrub email addresses, phone numbers and API-key-shaped strings
    from ``text`` before it goes into a model.

    This is the ``"text"`` from :func:`redact_report`; see that
    function for the exact rules. Non-string input raises TypeError.
    """
    return redact_report(text)["text"]


# Atoms for fit_text(): whitespace runs, ASCII words, single CJK
# characters, and single other characters. The atoms concatenate back
# to the original text exactly, and the token estimate of a run of
# atoms is the sum of the atoms' estimates (a word is never split
# across two atoms, and neighbouring atoms never merge into a longer
# word), so head/tail budgets can be counted atom by atom.
_ATOM_RE = re.compile(
    r"\s+|[A-Za-z0-9_]+|[\u2e80-\u9fff\uac00-\ud7af\uf900-\ufaff"
    r"\U00020000-\U0002ffff]|."
)


def _fit_marker(truncated_tokens: int) -> str:
    return f"... [truncated {truncated_tokens} tokens] ..."


def fit_report(text: str, budget: int, head_ratio: float = 0.5) -> dict:
    """Truncate ``text`` to at most ``budget`` estimated tokens.

    Returns ``{"text": <fitted text>, "original_tokens": n,
    "fitted_tokens": m, "truncated_tokens": k, "truncated": bool}``,
    where k is the number of tokens cut from the middle (the number
    the marker reports) and m counts the kept head/tail plus the
    marker itself, so m + k is original_tokens plus the marker cost.

    Behaviour:
      * If ``text`` already fits (``estimate_tokens(text) <= budget``),
        it is returned unchanged, ``truncated`` is False and
        ``truncated_tokens`` is 0.
      * Otherwise the head and the tail are kept and the middle is
        folded away behind a ``... [truncated N tokens] ...`` marker,
        where N is the number of tokens cut from the middle. The head
        gets ``head_ratio`` of the room left after the marker, the
        tail gets the rest. Words are never split: truncation happens
        at atom boundaries (ASCII words, single CJK characters,
        single symbols), and the result is guaranteed to cost at most
        ``budget`` estimated tokens -- the marker's own cost is counted
        in the budget.
      * An empty text fits any budget and is returned unchanged.

    Args:
        text: the text to fit.
        budget: maximum estimated tokens for the result (see
            :func:`estimate_tokens`). Must leave room for the marker
            plus at least one token of head and one of tail when the
            text needs truncating.
        head_ratio: fraction of the post-marker room given to the
            head (0 < head_ratio < 1, default 0.5).

    Raises:
        TypeError: if ``text`` is not a string, ``budget`` is not an
            integer, or ``head_ratio`` is not a real number.
        ValueError: if ``budget`` < 1, ``head_ratio`` is outside
            (0, 1), or the budget is too small to hold the marker
            plus a head and a tail token.
    """
    if not isinstance(text, str):
        raise TypeError(f"fit_report expects str, got {type(text).__name__}")
    if isinstance(budget, bool) or not isinstance(budget, int):
        raise TypeError(
            f"fit_report budget expects int, got {type(budget).__name__}"
        )
    if isinstance(head_ratio, bool) or not isinstance(head_ratio, (int, float)):
        raise TypeError(
            f"fit_report head_ratio expects a number, "
            f"got {type(head_ratio).__name__}"
        )
    if budget < 1:
        raise ValueError(f"fit_report budget must be >= 1, got {budget}")
    if not 0 < head_ratio < 1:
        raise ValueError(
            f"fit_report head_ratio must be between 0 and 1, got {head_ratio}"
        )

    original_tokens = estimate_tokens(text)
    if original_tokens <= budget:
        return {
            "text": text,
            "original_tokens": original_tokens,
            "fitted_tokens": original_tokens,
            "truncated_tokens": 0,
            "truncated": False,
        }

    marker_tokens = estimate_tokens(_fit_marker(original_tokens))
    available = budget - marker_tokens
    if available < 2:
        raise ValueError(
            f"fit_report budget {budget} is too small: the truncation "
            f"marker alone costs {marker_tokens} tokens, leaving "
            f"{available} for head and tail (need at least 2)"
        )
    head_target = min(int(available * head_ratio), available - 1)
    head_target = max(head_target, 1)
    tail_target = available - head_target

    atoms = _ATOM_RE.findall(text)
    atom_tokens = [estimate_tokens(atom) for atom in atoms]

    def _take_from_start(target: int) -> int:
        """Number of leading atoms worth at most ``target`` tokens."""
        total = 0
        count = 0
        for tokens in atom_tokens:
            if total > 0 and total + tokens > target:
                break
            total += tokens
            count += 1
        return count

    def _take_from_end(target: int) -> int:
        """Number of trailing atoms worth at most ``target`` tokens."""
        total = 0
        count = 0
        for tokens in reversed(atom_tokens):
            if total > 0 and total + tokens > target:
                break
            total += tokens
            count += 1
        return count

    head_count = _take_from_start(head_target)
    tail_count = _take_from_end(tail_target)
    # Never take an empty head/tail when atoms exist: a single long
    # word can exceed its target on its own, and an empty side would
    # silently drop the head or the tail entirely. The trim loop below
    # still guarantees the budget.
    if atoms and head_count == 0:
        head_count = 1
    if atoms and tail_count == 0:
        tail_count = 1
    # Head and tail must not overlap.
    if head_count + tail_count > len(atoms):
        tail_count = max(0, len(atoms) - head_count)

    def _build(head_n: int, tail_n: int) -> tuple:
        head = "".join(atoms[:head_n]).rstrip()
        tail = "".join(atoms[len(atoms) - tail_n :]).lstrip() if tail_n else ""
        head_t = estimate_tokens(head)
        tail_t = estimate_tokens(tail)
        truncated = original_tokens - head_t - tail_t
        result = head
        if head and tail:
            result += " "
        result += _fit_marker(truncated)
        if tail:
            result += " " + tail
        return result, head_t, tail_t, truncated

    result, head_t, tail_t, truncated = _build(head_count, tail_count)
    # Guarantee the budget: drop one token-bearing atom at a time
    # (tail first, then head) until the result fits. Each drop cuts
    # at least one token, and the marker alone always fits, so this
    # terminates.
    while estimate_tokens(result) > budget:
        if tail_count > 0:
            tail_count -= 1
        elif head_count > 0:
            head_count -= 1
        else:
            break
        result, head_t, tail_t, truncated = _build(head_count, tail_count)

    return {
        "text": result,
        "original_tokens": original_tokens,
        "fitted_tokens": estimate_tokens(result),
        "truncated_tokens": truncated,
        "truncated": True,
    }


def fit_text(text: str, budget: int, head_ratio: float = 0.5) -> str:
    """Truncate ``text`` to at most ``budget`` estimated tokens.

    This is the ``"text"`` from :func:`fit_report`; see that function
    for the exact rules. Text that already fits is returned unchanged.
    """
    return fit_report(text, budget, head_ratio=head_ratio)["text"]


# Leftover brace constructs once well-formed placeholders are removed:
# a malformed {{...}}, or a bare {{ / }} with no partner.
_MALFORMED_BRACE_RE = re.compile(r"\{\{[^{}]*\}\}|\{\{|\}\}")


def validate_prompt(template: str, variables=None, budget=None) -> dict:
    """Check a prompt template before it is sent to a model.

    Unlike :func:`render_prompt`, which raises on the first problem,
    this collects every problem into a report so a template author
    (or a CI gate) sees them all in one pass:

    Returns a dict with:
      * ``valid`` -- True only when there are no issues;
      * ``variables`` -- placeholders the template needs, in
        first-appearance order (see :func:`list_prompt_variables`);
      * ``missing`` -- needed variables with no value supplied;
      * ``empty`` -- supplied variables whose value is ``None`` or
        blank/whitespace-only (``0`` and ``False`` are real values);
      * ``unused`` -- supplied variables the template never uses.
        Reported as a warning only: it does not make the prompt
        invalid, matching ``render_prompt`` ignoring extra values;
      * ``unresolved`` -- ``{{...}}`` constructs that would survive
        into the sent prompt: malformed placeholders in the template
        (``{{not-a-name}}``, a bare ``{{`` or ``}}`` -- there is no
        brace escaping, so literal double braces count too) and
        well-formed placeholders introduced by a variable *value*;
      * ``rendered`` -- the rendered prompt, or ``None`` when a
        variable is missing and it cannot be rendered;
      * ``tokens`` -- :func:`estimate_tokens` of the rendered prompt,
        or ``None`` when it could not be rendered;
      * ``budget`` / ``over_budget`` -- the budget checked (``None``
        when no budget was given) and whether ``tokens`` exceeds it;
      * ``fit`` -- when over budget, the :func:`fit_report` for
        truncating the rendered prompt into the budget, or ``None``
        when the budget is too small to hold the truncation marker;
      * ``issues`` -- one human-readable string per problem, empty
        when ``valid`` is True.

    Raises:
        TypeError: if ``template`` is not a string, ``variables`` is
            not a mapping, or ``budget`` is not an integer.
        ValueError: if ``budget`` is given and smaller than 1.
    """
    if not isinstance(template, str):
        raise TypeError(
            f"validate_prompt expects str, got {type(template).__name__}"
        )
    if variables is None:
        variables = {}
    if not isinstance(variables, dict) and not hasattr(variables, "keys"):
        raise TypeError(
            f"validate_prompt variables expects a mapping, "
            f"got {type(variables).__name__}"
        )
    if budget is not None:
        if isinstance(budget, bool) or not isinstance(budget, int):
            raise TypeError(
                f"validate_prompt budget expects int, "
                f"got {type(budget).__name__}"
            )
        if budget < 1:
            raise ValueError(
                f"validate_prompt budget must be >= 1, got {budget}"
            )

    needed = list_prompt_variables(template)
    missing = [name for name in needed if name not in variables]
    empty = [
        name
        for name in needed
        if name in variables
        and (variables[name] is None or str(variables[name]).strip() == "")
    ]
    unused = [name for name in variables if name not in needed]

    # Malformed braces: whatever {{ / }} remains after removing the
    # well-formed placeholders. Values cannot hide these -- they are
    # in the template itself, so they are checked even when a
    # variable is missing and rendering is impossible.
    without_placeholders = _PLACEHOLDER_RE.sub("", template)
    unresolved = _MALFORMED_BRACE_RE.findall(without_placeholders)

    rendered = None
    tokens = None
    over_budget = False
    fit = None
    if not missing:
        rendered = render_prompt(template, variables)
        # Any well-formed placeholder still present came from a
        # value, not the template -- it would be sent unresolved.
        for name in list_prompt_variables(rendered):
            unresolved.append("{{" + name + "}}")
        tokens = estimate_tokens(rendered)
        if budget is not None and tokens > budget:
            over_budget = True
            try:
                fit = fit_report(rendered, budget)
            except ValueError:
                fit = None

    issues = []
    if missing:
        issues.append("missing variable(s): " + ", ".join(missing))
    if empty:
        issues.append("empty variable(s): " + ", ".join(empty))
    if unresolved:
        issues.append("unresolved placeholder(s): " + ", ".join(unresolved))
    if over_budget:
        issue = (
            f"rendered prompt is {tokens} tokens, over budget {budget}"
        )
        if fit is None:
            issue += " (budget too small to truncate into)"
        issues.append(issue)

    return {
        "valid": not issues,
        "variables": needed,
        "missing": missing,
        "empty": empty,
        "unused": unused,
        "unresolved": unresolved,
        "rendered": rendered,
        "tokens": tokens,
        "budget": budget,
        "over_budget": over_budget,
        "fit": fit,
        "issues": issues,
    }


def _keyword_list(keywords, name: str) -> list:
    """Normalise an expect/forbid argument to a deduplicated list.

    ``None`` means no keywords; a single string is one keyword (not
    an iterable of characters); anything else must be an iterable of
    non-empty strings. Order is first appearance, so reports read in
    the order the caller wrote the assertions.
    """
    if keywords is None:
        return []
    if isinstance(keywords, str):
        keywords = [keywords]
    try:
        items = list(keywords)
    except TypeError:
        raise TypeError(
            f"check_prompt {name} expects a string or an iterable of "
            f"strings, got {type(keywords).__name__}"
        ) from None
    result = []
    for item in items:
        if not isinstance(item, str):
            raise TypeError(
                f"check_prompt {name} expects strings, "
                f"got {type(item).__name__}"
            )
        if not item.strip():
            raise ValueError(
                f"check_prompt {name} keywords must not be empty"
            )
        if item not in result:
            result.append(item)
    return result


def check_prompt(template: str, variables=None, expect=None, forbid=None,
                 case_sensitive: bool = False) -> dict:
    """Render a prompt template and assert on its content.

    Where :func:`validate_prompt` checks the template is well-formed
    (variables supplied, nothing unresolved, within budget), this
    checks the *rendered text says what it must*: every ``expect``
    keyword present, no ``forbid`` keyword present. It is a cheap
    regression test for a stored prompt -- an edit that drops the
    "answer in JSON" instruction or lets a banned phrase back in
    fails here instead of reaching the model.

    Matching is substring, not word-boundary, so CJK keywords and
    phrases work the same as single English words. It is
    case-insensitive by default (``"JSON"`` matches ``"json"``);
    pass ``case_sensitive=True`` when case is part of the assertion.
    A keyword listed in both ``expect`` and ``forbid`` can never
    pass and is reported as contradictory rather than silently
    counted on one side.

    Returns a dict with:
      * ``passed`` -- True only when there are no issues;
      * ``variables`` -- placeholders the template needs, in
        first-appearance order (see :func:`list_prompt_variables`);
      * ``missing`` -- needed variables with no value supplied;
        when any are missing the template cannot be rendered, so
        ``rendered`` / ``tokens`` are ``None``, every expected
        keyword counts as missing, and no forbidden keyword is
        reported (there is no text to find it in);
      * ``rendered`` -- the rendered prompt, or ``None``;
      * ``tokens`` -- :func:`estimate_tokens` of the rendered
        prompt, or ``None`` when it could not be rendered;
      * ``expect`` / ``forbid`` -- the deduplicated keyword lists
        actually checked;
      * ``missing_keywords`` -- expected keywords not found;
      * ``forbidden_found`` -- forbidden keywords found;
      * ``contradictory`` -- keywords in both lists;
      * ``case_sensitive`` -- the matching mode used;
      * ``issues`` -- one human-readable string per problem, empty
        when ``passed`` is True.

    Raises:
        TypeError: if ``template`` is not a string, ``variables``
            is not a mapping, or ``expect`` / ``forbid`` is not a
            string or an iterable of strings.
        ValueError: if a keyword is empty or whitespace-only (it
            would match everywhere and assert nothing).
    """
    if not isinstance(template, str):
        raise TypeError(
            f"check_prompt expects str, got {type(template).__name__}"
        )
    if variables is None:
        variables = {}
    if not isinstance(variables, dict) and not hasattr(variables, "keys"):
        raise TypeError(
            f"check_prompt variables expects a mapping, "
            f"got {type(variables).__name__}"
        )
    expected = _keyword_list(expect, "expect")
    forbidden = _keyword_list(forbid, "forbid")
    contradictory = [word for word in expected if word in forbidden]

    needed = list_prompt_variables(template)
    missing = [name for name in needed if name not in variables]

    rendered = None
    tokens = None
    missing_keywords = list(expected)
    forbidden_found = []
    if not missing:
        rendered = render_prompt(template, variables)
        tokens = estimate_tokens(rendered)
        haystack = rendered if case_sensitive else rendered.casefold()

        def _present(keyword: str) -> bool:
            needle = keyword if case_sensitive else keyword.casefold()
            return needle in haystack

        missing_keywords = [
            word for word in expected if not _present(word)
        ]
        forbidden_found = [
            word for word in forbidden if _present(word)
        ]

    issues = []
    if missing:
        issues.append("missing variable(s): " + ", ".join(missing))
    if contradictory:
        issues.append(
            "keyword(s) both expected and forbidden: "
            + ", ".join(contradictory)
        )
    if missing_keywords and not missing:
        issues.append(
            "missing expected keyword(s): " + ", ".join(missing_keywords)
        )
    if forbidden_found:
        issues.append(
            "forbidden keyword(s) present: " + ", ".join(forbidden_found)
        )

    return {
        "passed": not issues,
        "variables": needed,
        "missing": missing,
        "rendered": rendered,
        "tokens": tokens,
        "expect": expected,
        "forbid": forbidden,
        "missing_keywords": missing_keywords,
        "forbidden_found": forbidden_found,
        "contradictory": contradictory,
        "case_sensitive": bool(case_sensitive),
        "issues": issues,
    }


_SCHEMA_TYPES = (
    "string", "integer", "number", "boolean",
    "object", "array", "null", "any",
)
_SCHEMA_KEYS = {
    "type", "required", "properties", "additional_properties",
    "items", "enum", "minimum", "maximum",
    "min_length", "max_length", "min_items", "max_items",
}


def _json_type_name(value) -> str:
    """The schema type name of a parsed JSON value. ``bool`` is
    checked before ``int``: in Python ``True`` is an ``int``, but in
    JSON ``true`` is not a number and must not pass as one."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, dict):
        return "object"
    if isinstance(value, list):
        return "array"
    return type(value).__name__


def _type_matches(value, type_name: str) -> bool:
    if type_name == "any":
        return True
    if type_name == "number":
        # An integer is a valid number; a boolean is not.
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return _json_type_name(value) == type_name


def _check_schema(schema, path: str) -> None:
    """Reject a malformed schema loudly, naming where it is wrong.

    A typo'd key (``requried``) or a constraint that cannot apply to
    the declared type must fail here, not silently check nothing --
    a gate that quietly passes everything is worse than no gate.
    """
    where = f"invalid schema at {path}"
    if not isinstance(schema, dict):
        raise ValueError(
            f"{where}: schema must be an object, "
            f"got {_json_type_name(schema)}"
        )
    unknown = sorted(set(schema) - _SCHEMA_KEYS)
    if unknown:
        raise ValueError(
            f"{where}: unknown key(s): {', '.join(unknown)} "
            f"(allowed: {', '.join(sorted(_SCHEMA_KEYS))})"
        )
    types = schema.get("type")
    if types is not None:
        if isinstance(types, str):
            types = [types]
        if (
            not isinstance(types, list)
            or not types
            or any(not isinstance(t, str) for t in types)
        ):
            raise ValueError(
                f"{where}: 'type' must be a type name or a "
                "non-empty list of type names"
            )
        bad = [t for t in types if t not in _SCHEMA_TYPES]
        if bad:
            raise ValueError(
                f"{where}: unknown type(s): {', '.join(bad)} "
                f"(allowed: {', '.join(_SCHEMA_TYPES)})"
            )
        if len(set(types)) != len(types):
            raise ValueError(f"{where}: 'type' lists a type twice")
    declared = set(types) if types else None

    def _applies(key, kinds):
        if key in schema and declared is not None and not (
            declared & kinds or "any" in declared
        ):
            raise ValueError(
                f"{where}: '{key}' does not apply to type "
                f"{'/'.join(sorted(declared))}"
            )

    _applies("minimum", {"integer", "number"})
    _applies("maximum", {"integer", "number"})
    _applies("min_length", {"string"})
    _applies("max_length", {"string"})
    _applies("min_items", {"array"})
    _applies("max_items", {"array"})
    _applies("items", {"array"})
    _applies("properties", {"object"})
    _applies("required", {"object"})
    _applies("additional_properties", {"object"})

    for key in ("minimum", "maximum"):
        if key in schema and not _type_matches(schema[key], "number"):
            raise ValueError(f"{where}: '{key}' must be a number")
    if (
        "minimum" in schema
        and "maximum" in schema
        and schema["minimum"] > schema["maximum"]
    ):
        raise ValueError(
            f"{where}: minimum {schema['minimum']} is greater "
            f"than maximum {schema['maximum']}"
        )
    for low, high in (("min_length", "max_length"),
                      ("min_items", "max_items")):
        for key in (low, high):
            if key in schema and (
                isinstance(schema[key], bool)
                or not isinstance(schema[key], int)
                or schema[key] < 0
            ):
                raise ValueError(
                    f"{where}: '{key}' must be a non-negative integer"
                )
        if low in schema and high in schema and schema[low] > schema[high]:
            raise ValueError(
                f"{where}: {low} {schema[low]} is greater "
                f"than {high} {schema[high]}"
            )
    if "enum" in schema and (
        not isinstance(schema["enum"], list) or not schema["enum"]
    ):
        raise ValueError(f"{where}: 'enum' must be a non-empty list")
    if "required" in schema:
        required = schema["required"]
        if not isinstance(required, list) or any(
            not isinstance(name, str) or not name for name in required
        ):
            raise ValueError(
                f"{where}: 'required' must be a list of field names"
            )
        if len(set(required)) != len(required):
            raise ValueError(f"{where}: 'required' lists a field twice")
    if "additional_properties" in schema and not isinstance(
        schema["additional_properties"], bool
    ):
        raise ValueError(
            f"{where}: 'additional_properties' must be true or false"
        )
    if "properties" in schema:
        if not isinstance(schema["properties"], dict):
            raise ValueError(
                f"{where}: 'properties' must be an object of "
                "field name -> schema"
            )
        for name, subschema in schema["properties"].items():
            _check_schema(subschema, f"{path}.properties.{name}")
    if "items" in schema:
        _check_schema(schema["items"], f"{path}.items")


def _enum_contains(options, value) -> bool:
    """Enum membership, type-sensitive where JSON is: ``true`` does
    not match ``1`` even though Python says ``True == 1``."""
    for option in options:
        if isinstance(option, bool) != isinstance(value, bool):
            continue
        if option == value:
            return True
    return False


def _validate_value(value, schema, path: str, fields: list) -> list:
    """Validate one value, appending a per-field entry to ``fields``
    (parent before children) and returning this subtree's issues as
    ``"path: message"`` strings. A container whose child failed
    fails too, naming the child, so the field list never shows a
    passing parent over a failing child."""
    entry = {"field": path, "status": "pass", "issues": []}
    fields.append(entry)
    own = []    # violations of this value itself
    child_issues = []

    types = schema.get("type")
    if types is not None:
        if isinstance(types, str):
            types = [types]
        if not any(_type_matches(value, t) for t in types):
            own.append(
                f"expected {' or '.join(types)}, "
                f"got {_json_type_name(value)}"
            )
            # Nothing else can be meaningfully checked on a value
            # of the wrong kind; one clear issue beats a cascade.
            entry["status"] = "fail"
            entry["issues"] = own
            return [f"{path}: {issue}" for issue in own]

    if "enum" in schema and not _enum_contains(schema["enum"], value):
        own.append(
            "value "
            + json.dumps(value, ensure_ascii=False)
            + " is not one of "
            + json.dumps(schema["enum"], ensure_ascii=False)
        )
    if "minimum" in schema or "maximum" in schema:
        if not _type_matches(value, "number"):
            own.append(
                f"expected a number to check the range, "
                f"got {_json_type_name(value)}"
            )
        else:
            if "minimum" in schema and value < schema["minimum"]:
                own.append(
                    f"value {value} is below minimum {schema['minimum']}"
                )
            if "maximum" in schema and value > schema["maximum"]:
                own.append(
                    f"value {value} is above maximum {schema['maximum']}"
                )
    if "min_length" in schema or "max_length" in schema:
        if not isinstance(value, str):
            own.append(
                f"expected a string to check the length, "
                f"got {_json_type_name(value)}"
            )
        else:
            if "min_length" in schema and len(value) < schema["min_length"]:
                own.append(
                    f"length {len(value)} is below "
                    f"min_length {schema['min_length']}"
                )
            if "max_length" in schema and len(value) > schema["max_length"]:
                own.append(
                    f"length {len(value)} is above "
                    f"max_length {schema['max_length']}"
                )
    if "min_items" in schema or "max_items" in schema or "items" in schema:
        if not isinstance(value, list):
            own.append(
                f"expected an array, got {_json_type_name(value)}"
            )
        else:
            if "min_items" in schema and len(value) < schema["min_items"]:
                own.append(
                    f"{len(value)} item(s), below "
                    f"min_items {schema['min_items']}"
                )
            if "max_items" in schema and len(value) > schema["max_items"]:
                own.append(
                    f"{len(value)} item(s), above "
                    f"max_items {schema['max_items']}"
                )
            if "items" in schema:
                for index, item in enumerate(value):
                    child_issues += _validate_value(
                        item, schema["items"], f"{path}[{index}]", fields
                    )
    if (
        "properties" in schema
        or "required" in schema
        or "additional_properties" in schema
    ):
        if not isinstance(value, dict):
            own.append(
                f"expected an object, got {_json_type_name(value)}"
            )
        else:
            properties = schema.get("properties", {})
            for name in schema.get("required", []):
                if name not in value:
                    missing_path = (
                        name if path == "$" else f"{path}.{name}"
                    )
                    fields.append({
                        "field": missing_path,
                        "status": "fail",
                        "issues": ["required field is missing"],
                    })
                    child_issues.append(
                        f"{missing_path}: required field is missing"
                    )
            for name, subschema in properties.items():
                if name in value:
                    child_path = (
                        name if path == "$" else f"{path}.{name}"
                    )
                    child_issues += _validate_value(
                        value[name], subschema, child_path, fields
                    )
            for name in value:
                if name in properties:
                    continue
                child_path = name if path == "$" else f"{path}.{name}"
                if schema.get("additional_properties") is False:
                    fields.append({
                        "field": child_path,
                        "status": "fail",
                        "issues": ["unexpected field "
                                   "(additional_properties is false)"],
                    })
                    child_issues.append(
                        f"{child_path}: unexpected field "
                        "(additional_properties is false)"
                    )
                else:
                    # Present but unconstrained: still listed, so
                    # the report covers every field the model sent.
                    fields.append({
                        "field": child_path,
                        "status": "pass",
                        "issues": [],
                    })

    if child_issues:
        failed = []
        for issue in child_issues:
            child = issue.split(": ", 1)[0]
            if child not in failed:
                failed.append(child)
        own.append(
            "contains invalid field(s): " + ", ".join(failed)
        )
    entry["issues"] = own
    entry["status"] = "fail" if own else "pass"
    return [f"{path}: {issue}" for issue in own] + child_issues


def validate_schema(data, schema) -> dict:
    """Validate parsed JSON ``data`` against a mini ``schema``.

    The schema is a deliberately small, JSON-Schema-flavoured subset
    -- enough to gate a model's structured output, nothing more:

    .. code-block:: json

        {"type": "object",
         "required": ["name", "age"],
         "additional_properties": false,
         "properties": {
           "name": {"type": "string", "min_length": 1, "max_length": 50},
           "age":  {"type": "integer", "minimum": 0, "maximum": 150},
           "role": {"type": "string", "enum": ["admin", "user"]},
           "tags": {"type": "array", "items": {"type": "string"}},
           "nick": {"type": ["string", "null"]}}}

    Types are ``string`` / ``integer`` / ``number`` / ``boolean`` /
    ``object`` / ``array`` / ``null`` / ``any`` (a list allows any
    of them; an integer counts as a number, a boolean never does).
    ``minimum``/``maximum`` are inclusive, lengths count characters,
    objects and arrays nest through ``properties`` / ``items``, and
    ``additional_properties: false`` rejects fields the schema does
    not name. Every violation is collected, not just the first.

    Returns a dict with ``valid``, ``fields`` (one
    ``{field, status, issues}`` entry per field checked, dotted
    paths for nesting, ``tags[0]`` for items, a container failing
    when a child does), ``issues`` (every violation as
    ``"path: message"``), ``checked`` (the field count) and
    ``data`` (the value that was checked).

    Raises:
        TypeError: if ``schema`` is not a dict.
        ValueError: if the schema itself is malformed (unknown key
            or type, a constraint that cannot apply to the declared
            type, ``minimum`` above ``maximum``, ...). A bad schema
            is a programming error, never a passing report.
    """
    if not isinstance(schema, dict):
        raise TypeError(
            f"validate_schema schema expects dict, "
            f"got {type(schema).__name__}"
        )
    _check_schema(schema, "schema")
    fields = []
    issues = _validate_value(data, schema, "$", fields)
    # The root entry only earns its place when the root itself is
    # the value being judged (a scalar/array root, or a root-level
    # violation); over an object's fields it would just be noise,
    # and its rollup issue would duplicate the children's.
    root = fields[0]
    if len(fields) > 1 and all(
        issue.startswith("contains invalid field(s):")
        for issue in root["issues"]
    ):
        fields.pop(0)
        issues = [
            issue for issue in issues
            if not issue.startswith("$: contains invalid field(s):")
        ]
    return {
        "valid": not issues,
        "fields": fields,
        "issues": issues,
        "checked": len(fields),
        "data": data,
    }


def validate_output(text: str, schema) -> dict:
    """Validate raw model ``text`` against ``schema``.

    The JSON payload is pulled out of the text first (see
    :func:`extract_json`), so prose, a ```json fence, or both around
    it are fine. Text with no valid JSON object/array at all is a
    failed report (``data`` is ``None``), not an exception -- for a
    CI gate that is exactly the failure it exists to catch. A
    malformed schema still raises, as in :func:`validate_schema`.
    """
    if not isinstance(text, str):
        raise TypeError(
            f"validate_output expects str, got {type(text).__name__}"
        )
    if not isinstance(schema, dict):
        raise TypeError(
            f"validate_output schema expects dict, "
            f"got {type(schema).__name__}"
        )
    _check_schema(schema, "schema")
    try:
        data = extract_json(text)
    except ValueError:
        issue = "no valid JSON object or array found in text"
        return {
            "valid": False,
            "fields": [{
                "field": "$",
                "status": "fail",
                "issues": [issue],
            }],
            "issues": [f"$: {issue}"],
            "checked": 1,
            "data": None,
        }
    return validate_schema(data, schema)
