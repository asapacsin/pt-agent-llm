"""Run fixed, trusted SQL readiness probes. Never load model text or evaluation cases here."""

import argparse
import hashlib
import json
import random
import re
import shutil
import tempfile
from pathlib import Path

import duckdb


# Small, synthetic development fixture. All monetary amounts are integer cents.
TABLES = {
    "customers": ("id", "city"),
    "categories": ("id", "label"),
    "products": ("id", "category_id", "price"),
    "orders": ("id", "customer_id", "day_no"),
    "items": ("id", "order_id", "product_id", "quantity"),
    "refunds": ("id", "item_id"),
    "payments": ("id", "order_id", "method"),
    "shipments": ("id", "order_id", "days_late"),
}
LEGACY = {
    "customers": "c_m", "categories": "ct_m", "products": "p_m", "orders": "o_m",
    "items": "o_d", "refunds": "r_d", "payments": "px", "shipments": "sh",
    "id": "k", "city": "loc", "label": "lbl", "category_id": "ct_k", "price": "val",
    "customer_id": "c_k", "day_no": "dt", "order_id": "o_k", "product_id": "p_k",
    "quantity": "qty", "item_id": "i_k", "method": "mth", "days_late": "lag_d",
}
NULL_COUNT = "SELECT count(*) FROM shipments WHERE days_late IS NULL"
# Ordered results make repeated runs and browser parity comparisons unambiguous.
PROBES = [
    "SELECT count(*) FROM customers",
    "SELECT city, count(*) FROM customers GROUP BY city ORDER BY city",
    "SELECT label FROM categories ORDER BY label",
    "SELECT id, price FROM products ORDER BY price DESC, id LIMIT 5",
    "SELECT category_id, min(price), max(price) FROM products GROUP BY 1 ORDER BY 1",
    "SELECT day_no, count(*) FROM orders GROUP BY day_no ORDER BY day_no",
    "SELECT customer_id, count(*) FROM orders GROUP BY 1 ORDER BY 2 DESC, 1 LIMIT 10",
    "SELECT quantity, count(*) FROM items GROUP BY 1 ORDER BY 1",
    "SELECT count(DISTINCT item_id) FROM refunds",
    "SELECT method, count(*) FROM payments GROUP BY 1 ORDER BY 1",
    "SELECT days_late, count(*) FROM shipments GROUP BY 1 ORDER BY 1 NULLS LAST",
    NULL_COUNT,
    "SELECT count(*) FROM shipments WHERE days_late > 0",
    "SELECT c.city, count(*) FROM customers c JOIN orders o ON o.customer_id=c.id GROUP BY 1 ORDER BY 1",
    "SELECT sum(i.quantity*p.price) FROM items i JOIN products p ON i.product_id=p.id",
    "SELECT count(*) FROM orders o ANTI JOIN payments p ON p.order_id=o.id",
    "SELECT count(*) FROM customers c ANTI JOIN orders o ON o.customer_id=c.id",
    "SELECT i.product_id, count(*) FROM items i JOIN refunds r ON i.id=r.item_id GROUP BY 1 ORDER BY 1",
    "SELECT o.day_no, sum(i.quantity) FROM orders o JOIN items i ON o.id=i.order_id GROUP BY 1 ORDER BY 1",
    "SELECT c.label, sum(i.quantity) FROM categories c JOIN products p ON c.id=p.category_id "
    "JOIN items i ON p.id=i.product_id GROUP BY 1 ORDER BY 1",
]


def rows_for(seed):
    rng = random.Random(seed)
    return {
        "customers": [(i, rng.choice(["Porto", "Faro", "Lisbon"])) for i in range(80)],
        "categories": list(enumerate(["Books", "Toys", "Shoes", "Bags", "Food"])),
        "products": [(i, i % 5, rng.randrange(100, 5000)) for i in range(40)],
        "orders": [(i, rng.randrange(80), rng.randrange(1, 31)) for i in range(140)],
        "items": [(i, i % 140, rng.randrange(40), rng.randrange(1, 5)) for i in range(350)],
        "refunds": list(enumerate(rng.sample(range(350), 30))),
        "payments": [(i, i, rng.choice(["card", "cash"])) for i in range(120)],
        "shipments": [(i, i, rng.choice([None, 0, 0, 1, 2])) for i in range(100)],
    }


def make_fixture(path, rows, names):
    with duckdb.connect(str(path)) as db:
        for table, fields in TABLES.items():
            columns = ", ".join(names.get(field, field) for field in fields)
            row_params = "(" + ", ".join(["?"] * len(fields)) + ")"
            placeholders = ", ".join([row_params] * len(rows[table]))
            db.execute(
                f"CREATE TABLE {names.get(table, table)} ({columns}) AS FROM (VALUES {placeholders})",
                [value for row in rows[table] for value in row],
            )


def check_native(path, probes):
    with duckdb.connect(str(path), read_only=True, config={"enable_external_access": False}) as db:
        results = []
        for sql in probes:
            first = db.execute(sql).fetchall()
            if not 1 <= len(first) <= 50 or first != db.execute(sql).fetchall():
                raise ValueError(f"Expected stable results of 1–50 rows for {sql}")
            results.append(first)
    return results


def check_coincidence(root):
    # These two seeds accidentally give the same answer to a NULL count.
    # The constant answer should fail once one shipment changes.
    rows = rows_for(17)
    shipments = rows["shipments"]
    index = next(i for i, row in enumerate(shipments) if row[2] is None)
    shipments[index] = (*shipments[index][:2], 0)
    changed = root / "changed.duckdb"
    make_fixture(changed, rows, {})
    counts = []
    for path in (root / "shop-17.duckdb", root / "shop-29.duckdb", changed):
        correct, constant = check_native(path, [NULL_COUNT, "SELECT 19"])
        counts.append(correct[0][0])
        if (correct == constant) != (path != changed):
            raise RuntimeError("Unexpected constant-answer control result")
    return counts


def check_isolation(path):
    """Exercise a single read-only fixture using the existing Linux sandbox supervisor."""
    import _duckdb
    from pt_agent.sandbox import Sandbox

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        runtime = root / "runtime"
        runtime.mkdir()
        extension = Path(_duckdb.__file__)
        shutil.copyfile(extension, runtime / extension.name)
        database = runtime / "shop.duckdb"
        shutil.copyfile(path, database)
        marker = root / "private-canary"
        marker.touch()
        config = {
            "_root": str(Path(__file__).resolve().parents[1]),
            "sandbox": {"enabled": True, "runtime_mounts": [str(runtime)]},
        }
        with Sandbox.open(config, run_dir=root / "runs" / "probe") as sandbox:
            connect = f"""
import os
import sys
sys.path.insert(0, {str(runtime)!r})
import _duckdb as duckdb
if os.path.exists({str(marker)!r}) or os.access({str(database)!r}, os.W_OK):
    raise RuntimeError("Unexpected file access")
db = duckdb.connect({str(database)!r}, read_only=True,
                    config={{'threads': 1, 'enable_external_access': False}})
"""
            slow = sandbox.run_python(connect + """
print("connected", flush=True)
db.execute("SELECT sum(i % 7) FROM range(10000000000) t(i)")
""", timeout=2)
            if not slow.timed_out or slow.stdout.strip() != "connected":
                raise RuntimeError(slow.stderr or "SQL timeout control failed")
            checks = """
try:
    db.execute("SELECT * FROM read_text('/proc/self/status')")
except duckdb.PermissionException:
    pass
else:
    raise RuntimeError("Expected external file access denial")
try:
    db.execute("DELETE FROM orders WHERE false")
except duckdb.InvalidInputException:
    pass
else:
    raise RuntimeError("Expected read-only enforcement")
print(db.execute("SELECT count(*) FROM orders").fetchone()[0])
"""
            times = []
            for _ in range(5):
                probe = sandbox.run_python(connect + checks)
                if not probe.ok or probe.stdout.strip() != "140":
                    raise RuntimeError(probe.stderr or probe.stdout)
                times.append(round(probe.duration, 3))
            return {"status": "passed", "sql_timeout_seconds": 2, "child_seconds": times}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isolation", action="store_true", help="Require the Linux Bubblewrap probe")
    parser.add_argument("--browser", type=Path, help="Path to node_modules for the Chromium probe")
    args = parser.parse_args()
    report = {
        "duckdb": duckdb.__version__, "fixtures": {}, "probes_per_fixture": len(PROBES),
        "tables": len(TABLES), "sandbox_probe": "skipped", "browser": "skipped",
    }
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        for seed in (17, 29):
            rows = rows_for(seed)
            report["rows"] = sum(map(len, rows.values()))
            clean = root / f"shop-{seed}.duckdb"
            legacy = root / f"legacy-{seed}.duckdb"
            make_fixture(clean, rows, {})
            make_fixture(legacy, rows, LEGACY)
            expected = check_native(clean, PROBES)
            legacy_sql = [rename_identifiers(query) for query in PROBES]
            if check_native(legacy, legacy_sql) != expected:
                raise RuntimeError("Schema variants disagree")
            report["fixtures"][seed] = {
                "data_sha256": hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
                "clean_sha256": hashlib.sha256(clean.read_bytes()).hexdigest(),
                "legacy_sha256": hashlib.sha256(legacy.read_bytes()).hexdigest(),
                "clean_bytes": clean.stat().st_size,
            }
            if seed == 17:
                if args.isolation:
                    report["sandbox_probe"] = check_isolation(clean)
                if args.browser:
                    from scripts.check_sql_browser import check_browser
                    report["browser"] = check_browser(args.browser, clean, PROBES, expected)
        report["null_counts_17_29_mutated"] = check_coincidence(root)
        print(json.dumps(report, indent=2))


def rename_identifiers(query):
    # This mapping is specific to the fixed, unquoted probe SQL above.
    return re.sub(r"\b\w+\b", lambda match: LEGACY.get(match[0], match[0]), query)


if __name__ == "__main__":
    main()
