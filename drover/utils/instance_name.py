"""Trailing per-line instance tag: ``... NAME <stem>``.

Lines generated from TSPLIB instances (``data_generation_code/tsplib_source.py``
and ``data_generation_code/generate_tsplib.py``) end with a `` NAME <stem>``
field, where ``<stem>`` is the ``.tsp`` filename without extension
(``berlin52``, ``kroA100``, ...).  The tag is ALWAYS the last field of the
line, after the ``Extra`` payload::

    <coords> output <tour> command <text> CondType <k> Extra <payload> NAME kroA100

Every parser that reads the ``Extra`` payload, or regex-scans a line for node
ids, must strip the tag first: TSPLIB stems contain digits (``kroA100``,
``a280``) that would otherwise be picked up as node ids, and
``ast.literal_eval("[1, 2] NAME kroA100")`` raises.  Use
:func:`split_instance_name`; put the tag back with :func:`append_instance_name`.

Lines without the tag pass through unchanged (``name`` is ``None``), so
non-TSPLIB datasets are unaffected.
"""
from __future__ import annotations

import re
from typing import Optional, Tuple

NAME_TAG = "NAME"

# The tag is the final field: whitespace, the keyword, whitespace, exactly one
# non-whitespace token, optional trailing whitespace, end of string.  A "NAME"
# word inside the command text is never followed by a lone token at the very
# end of the line (CondType/Extra come after the command), so it cannot match.
_NAME_RE = re.compile(r"\s+" + NAME_TAG + r"\s+(\S+)\s*$")


def split_instance_name(line: str) -> Tuple[str, Optional[str]]:
    """Split a trailing `` NAME <stem>`` tag off ``line``.

    Returns ``(line_without_tag, stem)``.  ``stem`` is ``None`` and the line
    is returned unchanged (apart from trailing whitespace) when no tag is
    present.  Trailing whitespace / newlines are removed in both cases so the
    tag can be re-attached with :func:`append_instance_name`.
    """
    line = line.rstrip()
    m = _NAME_RE.search(line)
    if m is None:
        return line, None
    return line[: m.start()], m.group(1)
