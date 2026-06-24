import sqlite3
import csv
import os

from config import DATABASE_NAME, BASE_DIR

# Explicit whitelist of tables allowed to be exported.
# Using f-string for table names is an anti-pattern (SQL injection risk even
# when the list is hardcoded). The whitelist makes intent explicit and prevents
# any future accidental expansion of the list to user-supplied values.
_ALLOWED_TABLES = frozenset([
    'tracking_logs',
    'zone_logs',
    'social_distance_logs',
    'alerts',
    'persons',
    'line_crossing_logs',
])


def export_to_csv(tables=None):
    """
    Export SQLite tables to flat CSV files in BASE_DIR.

    Args:
        tables: list of table names to export. Defaults to all allowed tables.
                Only names in _ALLOWED_TABLES are accepted.
    """
    if tables is None:
        tables = list(_ALLOWED_TABLES)

    # Validate every table name against the whitelist before touching SQLite
    invalid = [t for t in tables if t not in _ALLOWED_TABLES]
    if invalid:
        raise ValueError(f"[CSV Export] Rejected unknown table(s): {invalid}. "
                         f"Allowed: {sorted(_ALLOWED_TABLES)}")

    conn = sqlite3.connect(DATABASE_NAME)
    c = conn.cursor()

    exported = 0
    for table_name in tables:
        try:
            # Safe: table_name validated against whitelist above
            c.execute(f"SELECT * FROM {table_name}")   # noqa: S608
            rows = c.fetchall()

            if rows:
                col_names = [description[0] for description in c.description]
                csv_path = os.path.join(BASE_DIR, f"{table_name}.csv")

                with open(csv_path, 'w', newline='', encoding='utf-8') as f:
                    writer = csv.writer(f)
                    writer.writerow(col_names)
                    writer.writerows(rows)
                print(f"[CSV Export] Exported {len(rows)} rows → {table_name}.csv")
                exported += 1
            else:
                print(f"[CSV Export] Table '{table_name}' is empty, skipping.")
        except sqlite3.OperationalError as e:
            print(f"[CSV Export] Error reading '{table_name}': {e}")

    conn.close()
    print(f"[CSV Export] Done. {exported}/{len(tables)} tables exported to {BASE_DIR}")
    return exported


if __name__ == "__main__":
    export_to_csv()
