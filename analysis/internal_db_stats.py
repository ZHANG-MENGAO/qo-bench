# Run INTERNALLY on the machine that has the IE->SQL events DuckDB.
# Produces the numbers for rebuttal draft "UYxS Q6 — events-table sizes".
# Usage: python internal_db_stats.py [path/to/events_v2.duckdb]
import sys
import duckdb

db_path = sys.argv[1] if len(sys.argv) > 1 else "events_v2.duckdb"
con = duckdb.connect(db_path, read_only=True)

print("== Row count per table ==")
tables = ["events", "ma_details", "executive_change_details", "ipo_details",
          "stock_split_details", "event_companies", "event_sources",
          "deals", "firm_canonical", "firm_alias"]
for t in tables:
    n = con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
    print(f"{t:28s} {n:>8,}")

print("\n== events by event_type ==")
for row in con.execute(
    "SELECT event_type, COUNT(*) FROM events GROUP BY event_type ORDER BY 2 DESC"
).fetchall():
    print(f"{row[0]:28s} {row[1]:>8,}")

print("\n== distinct firms ==")
print("firm_canonical rows (canonical firms):",
      con.execute("SELECT COUNT(*) FROM firm_canonical").fetchone()[0])
print("distinct firms appearing in events:",
      con.execute(
          "SELECT COUNT(DISTINCT firm_id) FROM event_companies"
      ).fetchone()[0], "(adjust column name if schema differs)")
