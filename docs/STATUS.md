# Project status

This file records where Aura stands. It is filled in over the course of the
`chore/state-cleanup-docs` pull request; sections still to come are marked as such.

## Baseline (2026-12-16, `main` at `b8b5d6b`)

Measured in a fresh Python 3.13.18 virtual environment with every requirement
file installed at the newest versions their floors allow, and Node 22.23.5 /
npm 10.9.9 for the frontend.

| Check | Result |
|---|---|
| `pytest -q` | 5724 passed, 8 skipped, 1 failed, in 213 s |
| `ruff check .` | clean |
| `ruff format --check .` | clean (371 files) |
| `mypy` | clean, 141 source files |
| `npm run typecheck` (`web/frontend`) | clean |
| `npm run build` (`web/frontend`) | succeeds (Next.js 16.3.5, Turbopack) |

The one failure is
`tests/test_database_encryption.py::TestBackupAndRotation::test_an_unreadable_location_is_not_reported_as_a_wrong_key`.
It removes read permission from a file and expects opening it to fail; the
check environment runs as root, and root ignores file permissions.

No secrets, `.env` files or databases are tracked (`git ls-files`): `data/`
holds only `.gitkeep`.
