"""Where a card's saved configuration lives between opens.

A successful Write to card makes the draft the device's own configuration; the next
open of the same device row writes it to the card again.  It is the device's own
state, so it lives where the running program keeps such state, the checkout's
``.local`` folder (``zlc_durable.paths.local_folder``, as the SLM keeps its analysis
choices and the simulation its startup phase), one readable JSON document per card:
``.local/addressing/<name>.json``, the name the card's location gives (``location.row_name``),
never its bus number, which can change.

The same two functions read and write a configuration file the operator names (the editor's Save configuration /
Open configuration): one format, ``zlc.addressing.configuration`` at its current version, one implementation.
"""

from __future__ import annotations

from pathlib import Path

from zlc_durable import strict_json_loads, write_readable_json
from zlc_durable.paths import local_folder

from .config import CardConfig, config_from_json, config_json


def _file_name(key: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in str(key)) + ".json"


class ConfigStore:
    """One configuration file: a device row's saved one, or one the operator saves or opens."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    @classmethod
    def for_row(cls, key: str) -> "ConfigStore":
        return cls(local_folder("addressing") / _file_name(key))

    def load(self) -> CardConfig | None:
        """The saved configuration; None when there is none.  A file that cannot be read raises, naming it."""

        if not self.path.is_file():
            return None
        try:
            return config_from_json(strict_json_loads(self.path.read_text(encoding="utf-8"), str(self.path)))
        except (OSError, ValueError, TypeError, KeyError) as error:
            raise ValueError(f"the configuration file {self.path} cannot be read: {error}") from error

    def save(self, config: CardConfig) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        write_readable_json(self.path, config_json(config))


__all__ = ["ConfigStore"]
