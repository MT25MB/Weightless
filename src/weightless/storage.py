"""Storage-location policy shared by the pipeline and its CLIs.

Heavy datasets, checkpoints and weights belong on D:; this module is the one
implementation of that rule, kept out of scripts/ so both the orchestrators
and the leaf tools (train_student, export_quant) can import it without a
circular dependency.
"""

from __future__ import annotations

import re
from pathlib import PurePath

ALLOWED_DRIVES = ("D:",)
WINDOWS_DRIVE_RE = re.compile(r"^([A-Za-z]):(?:[\\/]|$)")


def drive_problems(path: PurePath, allowed: tuple[str, ...] = ALLOWED_DRIVES) -> list[str]:
    """Absolute Windows paths must be on an allowed drive; other shapes pass.

    pathlib has no drive concept on POSIX, so an explicit ``C:\\``/``D:\\``
    prefix is honoured from the text too: the storage policy is enforced
    identically on CI and on the workstation.
    """
    drive = path.drive.upper()
    if not drive:
        match = WINDOWS_DRIVE_RE.match(str(path))
        drive = f"{match.group(1).upper()}:" if match else ""
    if not drive:
        return []
    return [] if drive in allowed else [f"{path}: routed to {drive}, not {list(allowed)}"]
