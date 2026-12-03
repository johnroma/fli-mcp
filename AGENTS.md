# AGENTS.md

## Hard rule: SemVer on every merge to main

**Do not merge a PR into `main` in John's workspaces unless that same PR bumps
`version` in the applicable JavaScript/TypeScript app or release `package.json`.**
Use patch for fixes and maintenance (including docs, tests, CI, and internal
changes), minor for backward-compatible features, and major for breaking changes.
Use the latest remote `main` as the baseline and recalculate if it advances.
Keep affected lockfile metadata in sync; don't bump unrelated packages or runtime
copies. No applicable manifest means no bump is needed.

If a separate release PR or a post-merge release workflow conflicts with this
rule, stop the merge and reconcile it with John first. Don't bypass checks or
bump twice. This rule does not authorize tagging, publishing, or deployment.
See `~/projects/STRUCTURE.md` for the full workspace policy.

The JS release manifest is `fli-js/package.json`, not the example manifest.
The `release-npm.yml` workflow consumes the version already bumped in that PR;
it must never bump again or push a version commit to main. Python versioning is separate.

## Cursor Cloud specific instructions

### Overview

Fli is a Python library providing programmatic access to Google Flights data via reverse-engineered API. It offers a CLI (`fli`), MCP server (`fli-mcp` / `fli-mcp-http`), and Python API. No external services (databases, caches, etc.) are required.

### Development commands

All standard commands are in the `Makefile` and `CLAUDE.md`. Key ones:

- **Install deps**: `uv sync --all-extras`
- **Lint**: `make lint` (ruff)
- **Format**: `make format`
- **Tests**: `make test` (standard), `make test-all` (including fuzz)
- **CLI**: `uv run fli flights JFK LAX 2026-05-15`
- **MCP HTTP server**: `uv run fli-mcp-http` (serves at `http://127.0.0.1:8000/mcp/`)

### Testing caveats

- Tests under `tests/search/` hit the live Google Flights API and are rate-limited (HTTP 429). These will frequently fail in cloud/CI environments. All other tests (CLI, core, models, MCP) are self-contained and pass reliably.
- Run `uv run pytest -vv --ignore=tests/search/` to skip flaky API-dependent tests.
- One MCP test (`test_search_dates_round_trip`) also makes a live API call and may fail with empty results.

### Releasing

Python releases are manual: GitHub Actions → **Release** → Run workflow on `main`,
choose `bump=patch|minor|major|explicit`. Run with `dry_run=true` first to
preview. Bump logic is in `scripts/bump_version.py` (testable). See the
Releasing section in `CLAUDE.md` and the `.github/workflows/release*.yml`
workflows for the full process.

### MCP server notes

- The MCP HTTP endpoint requires `Accept: application/json, text/event-stream` header.
- The `fli/server/` module has been removed from the codebase.
