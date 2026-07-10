"""
One-time bulk seed of master_entity_alias from your existing master table
and whatever alias/alternate-name data you already maintain (e.g. an
existing "also known as" column, a legacy mapping spreadsheet, or simply
the canonical names themselves).

🔴 PLUGIN (8): this script's `iter_seed_aliases()` function is a placeholder.
Replace it with logic that reads your organization's real pre-existing
alias data (wherever it currently lives) and yields (master_entity_id,
alias_text) pairs. As written, it only seeds each master row's own
canonical name as an alias of itself, which is a safe no-op baseline but
does NOT give you any actual alias coverage (MSFT/Microsoft/etc.) beyond
what Tier 1's exact-name match already provides directly against the
master table.

Run once via: `python -m pipeline.seed_aliases`
"""
from __future__ import annotations

import logging
from typing import Iterator

from pipeline import db
from pipeline.resolve import normalize_name

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def iter_seed_aliases(conn) -> Iterator[tuple[int, str]]:
    # 🔴 PLUGIN (8): replace this loop with your real alias source.
    # Example of what a real implementation might look like:
    #
    #   cur = conn.cursor()
    #   cur.execute("SELECT vendor_id, alias_text FROM legacy_alias_mapping")
    #   for vendor_id, alias_text in cur.fetchall():
    #       yield vendor_id, alias_text
    #
    for row in db.fetch_master_rows(conn):
        yield row.id, row.name


def seed(conn) -> int:
    count = 0
    for master_id, alias in iter_seed_aliases(conn):
        if not alias or not alias.strip():
            continue
        db.register_alias(conn, master_id, alias, normalize_name(alias), source="seed")
        count += 1
    logger.info("Seeded %d aliases into master_entity_alias.", count)
    return count


if __name__ == "__main__":
    with db.get_connection() as conn:
        seed(conn)
