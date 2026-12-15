"""Rebuild daily_usage rollups from usage_logs for one or more UTC days.

Usage:
    .venv/bin/python scripts/rebuild_daily_usage.py
    .venv/bin/python scripts/rebuild_daily_usage.py --day 2026-12-15
    .venv/bin/python scripts/rebuild_daily_usage.py --days 7
"""

import argparse
import asyncio
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import sys

# Python puts scripts/ at sys.path[0], so add the repo root for `app` imports.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import settings
from app.db import create_engine_and_session_factory
from app.rollup import rebuild_daily_usage


async def _run(days: list[date]) -> int:
    engine, session_factory = create_engine_and_session_factory(settings.database_url)
    try:
        async with session_factory() as session:
            return await rebuild_daily_usage(session, days)
    finally:
        await engine.dispose()


def main() -> int:
    parser = argparse.ArgumentParser(description="Rebuild daily_usage from usage_logs")
    parser.add_argument("--day", help="Specific UTC date (YYYY-MM-DD)")
    parser.add_argument(
        "--days",
        type=int,
        default=1,
        help="Number of recent UTC days ending today to rebuild (default: 1)",
    )
    args = parser.parse_args()

    if args.day:
        target_days = [date.fromisoformat(args.day)]
    else:
        today = datetime.now(timezone.utc).date()
        target_days = [today - timedelta(days=offset) for offset in range(args.days)]

    rows = asyncio.run(_run(target_days))
    print(f"Rebuilt {rows} daily_usage row(s) across {len(target_days)} day(s).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
