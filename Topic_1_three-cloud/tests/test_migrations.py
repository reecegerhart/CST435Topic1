"""Static checks that migrations stay re-runnable (idempotent) and ordered."""
from __future__ import annotations

import re
from pathlib import Path

MIGRATIONS = sorted((Path(__file__).resolve().parent.parent / "db" / "migrations").glob("*.sql"))


def _sql(path: Path) -> str:
    # strip -- comments so prose in headers cannot trip the checks
    return "\n".join(line.split("--", 1)[0] for line in path.read_text().splitlines())


def test_migrations_are_numbered_in_order():
    names = [p.name for p in MIGRATIONS]
    assert names == sorted(names)
    assert names[0].startswith("001_")
    assert any(n.startswith("002_") for n in names)


def test_creates_use_if_not_exists():
    for path in MIGRATIONS:
        sql = _sql(path).lower()
        for stmt in re.findall(r"create\s+(?:unique\s+)?(?:table|index)\s+[^;]*", sql):
            assert "if not exists" in stmt, f"{path.name}: {stmt.strip()[:60]}"
        for stmt in re.findall(r"add\s+column\s+[^;]*", sql):
            assert "if not exists" in stmt, f"{path.name}: {stmt.strip()[:60]}"


def test_policies_and_constraints_are_dropped_before_created():
    for path in MIGRATIONS:
        sql = _sql(path).lower()
        for name in re.findall(r"create\s+policy\s+\"([^\"]+)\"", sql):
            assert f'drop policy if exists "{name}"' in sql
        for name in re.findall(r"add\s+constraint\s+(\w+)", sql):
            assert f"drop constraint if exists {name}" in sql


def test_002_makes_metrics_nullable_and_adds_status():
    sql = _sql(next(p for p in MIGRATIONS if p.name.startswith("002_"))).lower()
    for col in ("mse", "mae", "r2"):
        assert f"alter column {col} drop not null" in sql
    assert "add column if not exists status" in sql
    assert "add column if not exists loss_history" in sql
