"""Small general utilities. Pure standard library, each function is pure
(except generate_password, which draws from the secrets module)."""

import secrets
import string
from datetime import datetime, timezone
from urllib.parse import parse_qsl, urlsplit

# Characters that are easy to confuse at a glance (lowercase L, digit one,
# uppercase O, digit zero, uppercase I).
_AMBIGUOUS = set("Il1O0")

# Formats accepted by parse_datetime_to_timestamp, in addition to what
# datetime.fromisoformat already handles (ISO 8601 with "T" or a space,
# optional seconds, optional timezone offset or "Z").
_EXTRA_DATETIME_FORMATS = (
    "%Y-%m-%d %H:%M",
    "%Y-%m-%d %H:%M:%S",
    "%Y/%m/%d %H:%M:%S",
    "%Y/%m/%d %H:%M",
    "%Y/%m/%d",
    "%d %b %Y %H:%M:%S",
    "%d %b %Y",
)


def timestamp_to_iso(ts: float, utc: bool = False, fmt: str | None = None) -> str:
    """Format a Unix timestamp as a date-time string.

    Default is local time in "YYYY-MM-DD HH:MM:SS" form; utc=True uses UTC
    and appends "Z". fmt overrides the format (strftime syntax).
    """
    if not isinstance(ts, (int, float)) or isinstance(ts, bool):
        raise ValueError(f"timestamp must be a number, got {ts!r}")
    dt = datetime.fromtimestamp(ts, tz=timezone.utc if utc else None)
    if fmt is not None:
        return dt.strftime(fmt)
    if utc:
        return dt.strftime("%Y-%m-%d %H:%M:%S") + "Z"
    return dt.strftime("%Y-%m-%d %H:%M:%S")


def parse_datetime_to_timestamp(text: str, utc: bool = False) -> float:
    """Parse a date-time string into a Unix timestamp.

    Accepts ISO 8601 ("2024-01-01", "2024-01-01T12:00:00",
    "2024-01-01 12:00:00+08:00") and a few common variants
    ("2024/01/01 12:00:00", "01 Jan 2024"). A string with an explicit
    timezone offset is honoured as-is; a naive string is read as local
    time, or as UTC when utc=True. Raises ValueError for unparseable input.
    """
    text = text.strip()
    if not text:
        raise ValueError("timestamp expects a date-time string, got an empty one")
    parsed = None
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        for candidate in _EXTRA_DATETIME_FORMATS:
            try:
                parsed = datetime.strptime(text, candidate)
                break
            except ValueError:
                continue
    if parsed is None:
        raise ValueError(f"cannot parse date-time: {text!r}")
    if parsed.tzinfo is None:
        parsed = parsed.replace(
            tzinfo=timezone.utc if utc else datetime.now().astimezone().tzinfo
        )
    return parsed.timestamp()


def now_timestamp() -> int:
    """Current Unix timestamp (whole seconds)."""
    return int(datetime.now().timestamp())


def generate_password(
    length: int = 16,
    symbols: bool = True,
    digits: bool = True,
    lowercase: bool = True,
    uppercase: bool = True,
    exclude_ambiguous: bool = False,
) -> str:
    """Generate a strong random password (secrets module, not random).

    At least one character from every enabled class is guaranteed, so a
    16-character default password always mixes cases, digits and symbols.
    Raises ValueError for a non-positive length, for a length shorter than
    the number of enabled classes, or when every class is disabled.
    """
    if length < 1:
        raise ValueError(f"password length must be >= 1, got {length}")
    pools = []
    if lowercase:
        pools.append(string.ascii_lowercase)
    if uppercase:
        pools.append(string.ascii_uppercase)
    if digits:
        pools.append(string.digits)
    if symbols:
        pools.append(string.punctuation)
    if exclude_ambiguous:
        pools = ["".join(c for c in pool if c not in _AMBIGUOUS) for pool in pools]
    pools = [pool for pool in pools if pool]
    if not pools:
        raise ValueError("password needs at least one character class enabled")
    if length < len(pools):
        raise ValueError(
            f"password length {length} is shorter than the {len(pools)} "
            "enabled character classes"
        )
    chars = [secrets.choice(pool) for pool in pools]
    alphabet = "".join(pools)
    chars.extend(secrets.choice(alphabet) for _ in range(length - len(pools)))
    secrets.SystemRandom().shuffle(chars)
    return "".join(chars)


def parse_url(url: str) -> dict:
    """Break a URL into its components.

    Returns a dict with scheme, host, port (int or None), path, query
    (dict; a repeated key becomes a list) and fragment. Username and
    password are included only when present. Raises ValueError when the
    URL has no scheme, no host, or an invalid port.
    """
    parts = urlsplit(url.strip())
    if not parts.scheme:
        raise ValueError(f"urlparse expects a URL with a scheme, got {url!r}")
    if not parts.hostname:
        raise ValueError(f"urlparse expects a URL with a host, got {url!r}")
    try:
        port = parts.port
    except ValueError:
        raise ValueError(f"urlparse: invalid port in {url!r}") from None
    query: dict = {}
    for key, value in parse_qsl(parts.query, keep_blank_values=True):
        if key in query:
            existing = query[key]
            query[key] = (
                existing + [value] if isinstance(existing, list) else [existing, value]
            )
        else:
            query[key] = value
    result = {
        "scheme": parts.scheme,
        "host": parts.hostname,
        "port": port,
        "path": parts.path,
        "query": query,
        "fragment": parts.fragment,
    }
    if parts.username is not None:
        result["username"] = parts.username
    if parts.password is not None:
        result["password"] = parts.password
    return result


def count_text(text: str) -> dict:
    """Count lines, words and characters of a string.

    Lines are counted with splitlines() (a trailing newline does not add
    an empty line); words are whitespace-separated tokens; chars counts
    every character including newlines.
    """
    return {
        "lines": len(text.splitlines()),
        "words": len(text.split()),
        "chars": len(text),
    }


def count_file(path: str) -> dict:
    """Count lines, words and characters of a UTF-8 text file.

    Returns the counts plus the path. Raises ValueError when the file
    cannot be read.
    """
    try:
        with open(path, encoding="utf-8") as handle:
            text = handle.read()
    except OSError as exc:
        raise ValueError(f"lines cannot read {path!r}: {exc.strerror}") from None
    except UnicodeDecodeError:
        raise ValueError(f"lines cannot read {path!r}: not UTF-8 text") from None
    return {"path": path, **count_text(text)}


def count_files(paths: list) -> tuple:
    """Count several files; returns (per-file counts, totals dict)."""
    per_file = [count_file(path) for path in paths]
    totals = {
        key: sum(entry[key] for entry in per_file)
        for key in ("lines", "words", "chars")
    }
    return per_file, totals
