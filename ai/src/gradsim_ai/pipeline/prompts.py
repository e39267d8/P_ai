"""Versioned prompt template representation and loader."""

import re
from dataclasses import dataclass
from pathlib import Path

from gradsim_ai.contracts.errors import InvariantError

_PROMPT_FILENAME_RE = re.compile(r"^(?P<name>[a-z][a-z0-9_]*)\.v(?P<version>[1-9][0-9]*)\.md$")


@dataclass(frozen=True)
class PromptTemplate:
    """Immutable versioned prompt loaded from ``prompts/<name>.v<version>.md``."""

    prompt_id: str
    version: int
    content: str

    @property
    def version_ref(self) -> str:
        """Canonical version reference logged in ``TurnMeta.prompt_versions``."""
        return f"{self.prompt_id}@{self.version}"


def load_prompt_template(path: Path) -> PromptTemplate:
    """Load a versioned Markdown prompt template from disk.

    Raises:
        InvariantError: If the filename does not match ``<name>.v<version>.md`` or
            the file cannot be read / is empty.
    """
    match = _PROMPT_FILENAME_RE.match(path.name)
    if match is None:
        raise InvariantError(
            f"Prompt filename must match '<name>.v<version>.md', got {path.name!r}"
        )
    try:
        content = path.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise InvariantError(f"Failed to read prompt template {path}: {exc}") from exc
    if not content:
        raise InvariantError(f"Prompt template {path} is empty")

    return PromptTemplate(
        prompt_id=match.group("name"),
        version=int(match.group("version")),
        content=content,
    )
