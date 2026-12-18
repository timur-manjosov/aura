"""Why proactive relief answers or stays silent in a server, from counts only (6c).

    python scripts/diagnose_proactive.py data/aura.db [--days 14] [--guild ID] [--json]

A thin wrapper around `aura.db.proactive_diagnosis`, which is also runnable
inside the bot's container (the image has no scripts/ directory):

    docker compose exec aura python -m aura.db.proactive_diagnosis data/aura.db

The key is read from DATABASE_ENCRYPTION_KEY only; nothing but counts is printed.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from aura.db.proactive_diagnosis import run

if __name__ == "__main__":
    sys.exit(run(sys.argv[1:]))
