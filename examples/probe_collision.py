"""Probe-distance (collision) diagnostic for the hash table.

Inserts keys into a *bare* HashTable (no embedding storage, so it scales to 1e8
without allocating embeddings) and reports the distribution of each entry's
distance-from-home. That distance equals the number of probes a successful
lookup performs, so it is exactly the lookup probe cost.

Two knobs:
  --random      use pseudo-random int64 keys instead of the sequential range
  --decoupled   compute home as mix64(key) & mask (independent of the bucket
                selector bits) instead of the legacy key & mask
  --compare     run sequential x random x {legacy, decoupled} and print a table

Examples:
    python examples/probe_collision.py -n 100000000
    python examples/probe_collision.py -n 100000000 --random
    python examples/probe_collision.py -n 100000000 --compare
"""
import argparse
import numpy as np

from hashemb import _hashemb_cpp as cpp


def percentile(hist, hist_cap, q):
    total = int(hist.sum())
    if total == 0:
        return 0
    cum = np.cumsum(hist)
    idx = min(int(np.searchsorted(cum, q * total)), hist_cap)
    return f">={hist_cap}" if idx >= hist_cap else idx


def over(hist, hist_cap, thr):
    if thr + 1 <= hist_cap:
        return int(hist[thr + 1:].sum())
    return int(hist[hist_cap])


def run_one(start, n, batch, cap, hist_cap, random_mode, decoupled, n_queries=0):
    return cpp.bench_hash_probe_range(start, n, batch, cap, hist_cap,
                                      random_mode, decoupled, n_queries)


def summary(r, hist_cap, n):
    hist = r["hist"]
    total = int(r["n_entries"])
    ins = float(r["insert_s"])
    lk = float(r.get("lookup_s", -1.0))
    rf = float(r.get("raw_find_s", -1.0))
    nq = int(r.get("n_queries", 0))
    return {
        "entries": total,
        "mean": float(r["mean_dist"]),
        "max": int(r["max_dist"]),
        "p50": percentile(hist, hist_cap, 0.5),
        "p90": percentile(hist, hist_cap, 0.9),
        "p99": percentile(hist, hist_cap, 0.99),
        "p999": percentile(hist, hist_cap, 0.999),
        "gt16": 100.0 * over(hist, hist_cap, 16) / max(total, 1),
        "mkeys_s": (n / ins / 1e6) if ins > 0 else 0.0,
        "lookup_ns": (1e9 * lk / nq) if (lk > 0 and nq > 0) else float("nan"),
        "raw_ns": (1e9 * rf / nq) if (rf > 0 and nq > 0) else float("nan"),
        "lookup_miss": int(r.get("lookup_miss", 0)),
    }


def print_detail(r, hist_cap, n):
    s = summary(r, hist_cap, n)
    print("=" * 64)
    print(f"entries inserted    : {s['entries']:,}  "
          f"(num_entries={int(r['num_entries']):,})")
    print(f"insert time         : {float(r['insert_s']):.3f} s   "
          f"({s['mkeys_s']:.2f} M keys/s)")
    print(f"max probe distance  : {s['max']:,}")
    print(f"mean probe distance : {s['mean']:.4f}")
    hist = r["hist"]
    print(f"overflow (>={hist_cap}) : {int(hist[hist_cap]):,}")
    print("-" * 64)
    for q, key in ((0.5, "p50"), (0.9, "p90"), (0.99, "p99"),
                   (0.999, "p99.9"), (0.9999, "p99.99")):
        print(f"{key:<8} probe dist : {percentile(hist, hist_cap, q)}")
    print("-" * 64)
    print("tail: fraction with probe distance > threshold")
    for thr in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024):
        b = over(hist, hist_cap, thr)
        print(f"  > {thr:5d} : {b:>15,}  ({100.0 * b / max(s['entries'], 1):8.4f}%)")
    print("-" * 64)
    bs, bc = r["bucket_size"], r["bucket_cap"]
    print("per-bucket load factor:", ", ".join(
        f"{bs[b] / bc[b]:.3f}" if bc[b] else "0" for b in range(len(bs))))
    print("=" * 64)


def print_compare(n, batch, cap, hist_cap, start, n_queries):
    rows = []
    for random_mode, scen in ((False, "seq 1..N"), (True, "random64")):
        for decoupled, home in ((False, "legacy(16)"), (True, "decoupled")):
            r = run_one(start, n, batch, cap, hist_cap, random_mode, decoupled,
                        n_queries)
            s = summary(r, hist_cap, n)
            rows.append((scen, home, s))

    hdr = (f"{'scenario':<10} {'home':<12} {'mean':>6} {'p99':>5} {'max':>5} "
           f"{'>16%':>6} {'ins M/s':>8} {'raw ns':>7} {'lk ns':>7} {'lk M/s':>7} "
           f"{'miss':>5}")
    print("=" * len(hdr))
    print(f"probe + lookup comparison  n={n:,}  queries={n_queries:,}  batch={batch:,}")
    print("(legacy home = key&mask reuses the bucket bits; decoupled = mix64(key)&mask)")
    print("(raw ns = pure probe walk, no partition/lock; lk ns = full find_only pipeline)")
    print("=" * len(hdr))
    print(hdr)
    print("-" * len(hdr))
    for scen, home, s in rows:
        lk_ns = s["lookup_ns"]
        lk_ms = (1000.0 / lk_ns) if lk_ns == lk_ns and lk_ns > 0 else float("nan")
        print(f"{scen:<10} {home:<12} {s['mean']:>6.2f} {str(s['p99']):>5} "
              f"{s['max']:>5} {s['gt16']:>6.2f} {s['mkeys_s']:>8.2f} "
              f"{s['raw_ns']:>7.1f} {lk_ns:>7.1f} {lk_ms:>7.2f} {s['lookup_miss']:>5}")
    print("=" * len(hdr))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", "--num", type=int, default=100_000_000)
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--batch", type=int, default=1 << 20)
    ap.add_argument("--cap", type=int, default=0)
    ap.add_argument("--hist-cap", type=int, default=65536)
    ap.add_argument("--random", action="store_true")
    ap.add_argument("--decoupled", action="store_true")
    ap.add_argument("--queries", type=int, default=10_000_000,
                    help="number of lookup queries to time (0 = skip)")
    ap.add_argument("--compare", action="store_true")
    args = ap.parse_args()

    if args.compare:
        print_compare(args.num, args.batch, args.cap, args.hist_cap, args.start,
                      args.queries)
        return

    label = "random int64" if args.random else f"[{args.start}, {args.start + args.num})"
    home = "decoupled" if args.decoupled else "legacy(16)"
    print(f"keys: {label}  n={args.num:,}  batch={args.batch:,}  home={home}")
    print("inserting into bare HashTable (no embedding storage) ...")
    r = run_one(args.start, args.num, args.batch, args.cap, args.hist_cap,
                args.random, args.decoupled, args.queries)
    print_detail(r, args.hist_cap, args.num)
    if r.get("lookup_s", -1) > 0 and args.queries > 0:
        ns = 1e9 * float(r["lookup_s"]) / args.queries
        print(f"lookup (find_only)  : {ns:.1f} ns/key   "
              f"({1000.0 / ns:.2f} M keys/s)   miss={int(r['lookup_miss'])}")


if __name__ == "__main__":
    main()
