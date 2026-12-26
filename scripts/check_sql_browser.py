"""Optional offline browser check for the trusted queries in check_sql_mvp."""

import json
import math
import shutil
import statistics
import subprocess

from playwright.sync_api import sync_playwright


REPLAY = """
async queries => {
    const worker = new Worker('/worker.js');
    const db = new duckdb.AsyncDuckDB(new duckdb.VoidLogger(), worker);
    await db.instantiate(location.origin + '/duckdb.wasm');
    const bytes = await (await fetch('/shop.duckdb')).arrayBuffer();
    await db.registerFileBuffer('shop.duckdb', new Uint8Array(bytes));
    await db.open({path: 'shop.duckdb', accessMode: duckdb.DuckDBAccessMode.READ_ONLY});
    const con = await db.connect();
    const results = [];
    const times = [];
    for (let round = 0; round <= 5; round++) {
        for (const [index, sql] of queries.entries()) {
            const start = performance.now();
            const table = await con.query(sql);
            if (round > 0) times.push(performance.now() - start);
            // SUM(integer) can arrive as an Arrow DecimalBigNum (four words).
            // All numeric probes are exact integers in the JS safe range.
            const rows = table.toArray().map(row => row.toArray().map(value => {
                if (value === null || typeof value === 'string') return value;
                const n = Number(value);
                if (!Number.isSafeInteger(n)) throw new Error('Unsupported numeric result');
                return n;
            }));
            if (!round) results.push(rows);
            else if (JSON.stringify(rows) !== JSON.stringify(results[index]))
                throw new Error('WASM result changed on replay');
        }
    }
    const version = await db.getVersion();
    await con.close();
    await db.terminate();
    return {version, results, times, webgpu_api: !!navigator.gpu,
            webgpu_adapter: !!(await navigator.gpu?.requestAdapter())};
}
"""


def check_browser(modules, fixture, queries, expected):
    dist = modules / "@duckdb/duckdb-wasm/dist"
    bundle = subprocess.run(
        [modules / ".bin/esbuild", dist / "duckdb-browser.mjs", "--bundle",
         "--platform=browser", "--format=iife", "--global-name=duckdb"],
        capture_output=True, check=True,
    ).stdout
    origin = "http://localhost/"
    assets = {
        origin: {"body": '<script src="/bundle.js"></script>', "content_type": "text/html"},
        origin + "bundle.js": {"body": bundle, "content_type": "application/javascript"},
        origin + "worker.js": {"path": dist / "duckdb-browser-eh.worker.js"},
        origin + "duckdb.wasm": {"path": dist / "duckdb-eh.wasm", "content_type": "application/wasm"},
        origin + "shop.duckdb": {"path": fixture},
    }

    def respond(route):
        asset = assets.get(route.request.url)
        if asset:
            route.fulfill(**asset)
        else:
            route.abort()

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=shutil.which("chromium"))
        page = browser.new_page()
        page.context.route("**/*", respond)
        page.goto(origin)
        report = page.evaluate(REPLAY, queries)
        report["chromium"] = browser.version
        browser.close()
    actual = report.pop("results")
    for sql, wasm, native in zip(queries, actual, json.loads(json.dumps(expected)), strict=True):
        if wasm != native:
            raise ValueError(f"{sql}: WASM {wasm[:3]!r} vs native {native[:3]!r}")
    times = [round(t, 3) for t in report.pop("times")]
    report["matching_queries"] = len(queries)
    report["warm_sql_ms"] = {
        "n": len(times), "median": statistics.median(times),
        "p95": sorted(times)[math.ceil(0.95 * len(times)) - 1], "samples": times,
    }
    return report
