from __future__ import annotations

import argparse
import gc
import importlib.util
import os
import platform
import statistics
import sys
import time
import tracemalloc
from dataclasses import dataclass, field
from pathlib import Path

SECRET_SIZES = [
    ("1KB", 1024),
    ("100KB", 100 * 1024),
    ("1MB", 1024 * 1024),
    ("10MB", 10 * 1024 * 1024),
]


CONFIGS = [
    (3, 2),
    (5, 3),
    (10, 3),
    (10, 5),
]

DEFAULT_ITERATIONS = 3

DEFAULT_MAX_SECONDS = 600.0

ESTIMATE_SAMPLE_BYTES = 4096
TRACEMALLOC_SLOWDOWN_GUESS = 5.0
_SKIP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "env",
    "node_modules",
    "__pycache__",
    "site-packages",
}


def import_sss(explicit_path: str | None = None):
    here = Path(__file__).resolve().parent
    root = here.parent

    if explicit_path:
        return _load_from_file(Path(explicit_path))

    for p in (root, root / "src", here):
        if p.is_dir() and str(p) not in sys.path:
            sys.path.insert(0, str(p))
    try:
        import sss

        return sss
    except ImportError:
        pass

    for candidate in sorted(root.rglob("sss.py")):
        if not (set(candidate.parts) & _SKIP_DIRS):
            return _load_from_file(candidate)
    raise ImportError(
        "Could not import the 'sss' module. "
        "Run from the repository root or "
        "pass --sss-path /path/to/sss.py"
    )


def _load_from_file(path: Path):
    path = path.resolve()
    spec = importlib.util.spec_from_file_location("sss", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["sss"] = module
    spec.loader.exec_module(module)
    return module


@dataclass
class Result:
    size_label: str
    size_bytes: int
    peers: int
    threshold: int
    status: str = "OK"
    detail: str = ""
    iterations_done: int = 0
    split_times: list[float] = field(default_factory=list)
    recon_times: list[float] = field(default_factory=list)
    peak_mem_bytes: int | None = None
    share_payload_bytes: int = 0
    share_wire_bytes: int = 0
    est_iter_seconds: float | None = None

    @property
    def expansion(self) -> float:
        return self.share_payload_bytes / self.size_bytes if self.size_bytes else 0.0

    @property
    def split_mean(self) -> float:
        return statistics.fmean(self.split_times)

    @property
    def recon_mean(self) -> float:
        return statistics.fmean(self.recon_times)

    @property
    def split_throughput_mb_s(self) -> float:
        return (self.size_bytes / (1024 * 1024)) / self.split_mean

    @property
    def recon_throughput_mb_s(self) -> float:
        return (self.size_bytes / (1024 * 1024)) / self.recon_mean


def _check_shares(shares, n: int, size: int) -> None:
    if len(shares) != n:
        raise AssertionError(f"expected {n} shares, got {len(shares)}")
    for x, data in shares:
        if len(data) != size:
            raise AssertionError(f"share {x} has {len(data)} bytes, expected {size}")


def _pick_subset(shares, k: int, iteration: int):
    n = len(shares)
    start = iteration % n
    rotated = shares[start:] + shares[:start]
    return rotated[:k]


def _estimate_per_byte(sss, n: int, k: int) -> tuple[float, float]:
    sample = os.urandom(ESTIMATE_SAMPLE_BYTES)
    t0 = time.perf_counter()
    shares = sss.split_secret(sample, n, k)
    t1 = time.perf_counter()
    rec = sss.reconstruct_secret(shares[:k])
    t2 = time.perf_counter()
    if rec != sample:
        raise AssertionError("reconstruction mismatch on estimation sample")
    return (t1 - t0) / len(sample), (t2 - t1) / len(sample)


def run_config(
    sss,
    label: str,
    size: int,
    n: int,
    k: int,
    iterations: int,
    max_seconds: float,
    measure_memory: bool,
) -> Result:
    res = Result(label, size, n, k)

    if not (1 <= k <= n <= 255):
        res.status = "FAILED"
        res.detail = (
            f"invalid configuration (need 1 <= threshold <= peers <= 255): k={k}, n={n}"
        )
        return res

    try:
        split_pb, recon_pb = _estimate_per_byte(sss, n, k)
        res.est_iter_seconds = (split_pb + recon_pb) * size
        if max_seconds > 0 and res.est_iter_seconds > max_seconds:
            res.status = "SKIPPED"
            res.detail = (
                f"estimated {res.est_iter_seconds:.0f}s per iteration exceeds "
                f"--max-seconds={max_seconds:.0f}"
            )
            return res

        secret = os.urandom(size)  # untimed setup
        loop_start = time.perf_counter()
        for i in range(iterations):
            gc.collect()
            t0 = time.perf_counter()
            shares = sss.split_secret(secret, n, k)
            t1 = time.perf_counter()

            _check_shares(shares, n, size)
            subset = _pick_subset(shares, k, i)

            gc.collect()
            t2 = time.perf_counter()
            reconstructed = sss.reconstruct_secret(subset)
            t3 = time.perf_counter()

            if reconstructed != secret:
                raise AssertionError("reconstructed_secret != original_secret")

            res.split_times.append(t1 - t0)
            res.recon_times.append(t3 - t2)
            res.iterations_done += 1
            if i == 0:
                res.share_payload_bytes = sum(len(d) for _, d in shares)
                res.share_wire_bytes = res.share_payload_bytes + len(shares)
            del shares, subset, reconstructed

            if max_seconds > 0 and (time.perf_counter() - loop_start) > max_seconds:
                if res.iterations_done < iterations:
                    res.detail = (
                        f"stopped after {res.iterations_done}/{iterations} iterations"
                        "(time budget)"
                    )
                break

        est_split = split_pb * size
        fits = max_seconds <= 0 or est_split * TRACEMALLOC_SLOWDOWN_GUESS <= max_seconds
        if measure_memory and fits:
            gc.collect()
            tracemalloc.start()
            try:
                sss.split_secret(secret, n, k)
                _, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            res.peak_mem_bytes = peak
            del shares
        elif measure_memory:
            res.detail = (
                res.detail + "; " if res.detail else ""
            ) + "memory pass skipped (time budget)"
    except Exception as exc:
        res.status = "FAILED"
        res.detail = f"{type(exc).__name__}: {exc}"
        res.split_times.clear()
        res.recon_times.clear()
        res.peak_mem_bytes = None
        res.iterations_done = 0
    finally:
        gc.collect()
    return res


def fmt_bytes(num: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if abs(num) < 1024 or unit == "GB":
            return f"{num:.0f} {unit}" if unit == "B" else f"{num:.2f} {unit}"
        num /= 1024
    return f"{num:.2f} GB"


def fmt_time(values: list[float]) -> str:
    mean = statistics.fmean(values)
    if len(values) > 1:
        return f"{mean:.4f} ± {statistics.stdev(values):.4f}"
    return f"{mean:.4f}"


def md_table(header: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(header) + " |",
        "|" + "|".join("-" * (len(h) + 2) for h in header) + "|",
    ]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def render_markdown(
    results: list[Result], args, sss_module, total_seconds: float
) -> str:
    out: list[str] = ["## SSS Benchmark Results", ""]
    out.append(f"- Python {platform.python_version()} on {platform.platform()}")
    out.append(f"- SSS module: `{getattr(sss_module, '__file__', 'unknown')}`")
    out.append(
        f"- Iterations per configuration: {args.iterations}"
        "(values shown as mean ± sample stdev)"
    )
    out.append(f"- Total benchmark wall time: {total_seconds:.1f} s")
    out.append("")

    header = [
        "Secret Size",
        "Threshold",
        "Peers",
        "Iters",
        "Split Time (s)",
        "Reconstruction Time (s)",
        "Split Throughput (MB/s)",
        "Peak traced memory (MB)",
        "Total Share Size",
        "Expansion",
        "Status",
    ]
    rows = []
    for r in results:
        if r.status == "OK":
            mem = (
                f"{r.peak_mem_bytes / (1024 * 1024):.2f}"
                if r.peak_mem_bytes is not None
                else "n/a"
            )
            rows.append(
                [
                    r.size_label,
                    str(r.threshold),
                    str(r.peers),
                    str(r.iterations_done),
                    fmt_time(r.split_times),
                    fmt_time(r.recon_times),
                    f"{r.split_throughput_mb_s:.3f}",
                    mem,
                    fmt_bytes(r.share_payload_bytes),
                    f"{r.expansion:.2f}x",
                    "OK",
                ]
            )
        else:
            rows.append(
                [
                    r.size_label,
                    str(r.threshold),
                    str(r.peers),
                    "-",
                    "-",
                    "-",
                    "-",
                    "-",
                    "-",
                    "-",
                    f"{r.status}: {r.detail}",
                ]
            )
    out.append(md_table(header, rows))
    out.append("")
    out.append(
        "_Peak traced memory = peak of Python allocations seen by "
        "`tracemalloc` during one "
        "separate `split_secret` call (input secret excluded). "
        "It is not total process or "
        "system RAM. Total Share Size = "
        "sum of the share byte strings for all peers; "
        "including one x-coordinate byte per share adds `Peers` bytes._"
    )
    out.append("")

    ok = [r for r in results if r.status == "OK"]
    out.append("### Summary (measured)")
    out.append("")
    if not ok:
        out.append("No configuration completed successfully.")
    else:
        out.append(f"- Successful configurations: {len(ok)} of {len(results)}")
        out.append(
            f"- Average split time (mean of configuration means): "
            f"{statistics.fmean(r.split_mean for r in ok):.4f} s"
        )
        out.append(
            f"- Average reconstruction time (mean of configuration means): "
            f"{statistics.fmean(r.recon_mean for r in ok):.4f} s"
        )
        out.append(
            f"- Average split throughput: "
            f"{statistics.fmean(r.split_throughput_mb_s for r in ok):.3f} MB/s; "
            f"average reconstruction throughput: "
            f"{statistics.fmean(r.recon_throughput_mb_s for r in ok):.3f} MB/s"
        )
        mems = [r for r in ok if r.peak_mem_bytes is not None]
        if mems:
            top = max(mems, key=lambda r: r.peak_mem_bytes)
            out.append(
                f"- Highest peak traced memory:"
                "{top.peak_mem_bytes / (1024 * 1024):.2f} MB "
                f"({top.size_label}, {top.threshold}-of-{top.peers})"
            )
        exps = [r.expansion for r in ok]
        out.append(
            f"- Share expansion ratio range: {min(exps):.2f}x - {max(exps):.2f}x "
            f"(equals the peer count for each configuration)"
            if all(abs(r.expansion - r.peers) < 1e-9 for r in ok)
            else f"- Share expansion ratio range: {min(exps):.2f}x - {max(exps):.2f}x"
        )
        out.append("")

        sizes = [
            (label, b)
            for label, b in SECRET_SIZES_USED
            if any(r.size_label == label for r in ok)
        ]
        cfgs = sorted({(r.peers, r.threshold) for r in ok})
        if len(sizes) >= 1:
            out.append("**Time per secret byte (µs/byte), split / reconstruction**")
            out.append("")
            hdr = ["Threshold-of-Peers"] + [label for label, _ in sizes]
            body = []
            for n, k in cfgs:
                row = [f"{k}-of-{n}"]
                for label, _ in sizes:
                    m = next(
                        (
                            r
                            for r in ok
                            if (r.peers, r.threshold, r.size_label) == (n, k, label)
                        ),
                        None,
                    )
                    row.append(
                        "-"
                        if m is None
                        else (
                            f"{m.split_mean / m.size_bytes * 1e6:.2f} / "
                            f"{m.recon_mean / m.size_bytes * 1e6:.2f}"
                        )
                    )
                body.append(row)
            out.append(md_table(hdr, body))
            out.append("")

        out.append(
            "**Scaling with secret size** "
            "(first vs. last successful size per configuration)"
        )
        out.append("")
        any_line = False
        for n, k in cfgs:
            rs = sorted(
                (r for r in ok if (r.peers, r.threshold) == (n, k)),
                key=lambda r: r.size_bytes,
            )
            if len(rs) >= 2:
                a, b = rs[0], rs[-1]
                out.append(
                    f"- {k}-of-{n}: secret {a.size_label} -> {b.size_label} "
                    f"({b.size_bytes / a.size_bytes:.0f}x larger): split time "
                    f"{b.split_mean / a.split_mean:.1f}x, reconstruction time "
                    f"{b.recon_mean / a.recon_mean:.1f}x"
                )
                any_line = True
        if not any_line:
            out.append("- Not enough successful sizes to compare.")
        out.append("")

        out.append(
            "**Scaling with peer count / threshold** "
            "(smallest vs. largest peer count per secret size)"
        )
        out.append("")
        any_line = False
        for label, _ in sizes:
            rs = sorted(
                (r for r in ok if r.size_label == label),
                key=lambda r: (r.peers, r.threshold),
            )
            if len(rs) >= 2:
                a, b = rs[0], rs[-1]
                if (a.peers, a.threshold) != (b.peers, b.threshold):
                    out.append(
                        f"- {label}: {a.threshold}-of-{a.peers} ->"
                        f"{b.threshold}-of-{b.peers}:"
                        f"split time {b.split_mean / a.split_mean:.1f}x"
                        f"({a.split_mean:.4f}s ->"
                        f"{b.split_mean:.4f}s), reconstruction time"
                        f"{b.recon_mean / a.recon_mean:.1f}x"
                        f"({a.recon_mean:.4f}s -> {b.recon_mean:.4f}s)"
                    )
                    any_line = True
        if not any_line:
            out.append("- Not enough successful configurations to compare.")
        out.append("")

    problems = [r for r in results if r.status != "OK"]
    if problems:
        out.append("### Failed / skipped configurations")
        out.append("")
        for r in problems:
            out.append(
                f"- {r.size_label},"
                f"{r.threshold}-of-{r.peers}:"
                f"**{r.status}** - {r.detail}"
            )
        out.append("")

    out.append("### Network transfer")
    out.append("")
    out.append(
        "Not benchmarked: this script only targets `sss.py."
        "No network-transfer code was"
        "available when the script was written,"
        "and it deliberately does not simulate one"
        "with in-memory copies. SSS computation"
        "time above is therefore independent of any"
        "network time."
    )
    out.append("")
    return "\n".join(out)


SECRET_SIZES_USED = list(SECRET_SIZES)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Benchmark the SSS implementation.")
    p.add_argument(
        "--iterations",
        "-i",
        type=int,
        default=DEFAULT_ITERATIONS,
        help=f"iterations per configuration (default {DEFAULT_ITERATIONS})",
    )
    p.add_argument(
        "--sizes",
        default=None,
        help="comma-separated size labels to run, e.g. 1KB,100KB "
        f"(available: {','.join(label for label, _ in SECRET_SIZES)})",
    )
    p.add_argument(
        "--configs",
        default=None,
        help="comma-separated peers:threshold pairs, e.g. 3:2,10:5 "
        f"(default: {','.join(f'{n}:{k}' for n, k in CONFIGS)})",
    )
    p.add_argument(
        "--max-seconds",
        type=float,
        default=DEFAULT_MAX_SECONDS,
        help="per-configuration time budget in seconds, 0 = unlimited "
        f"(default {DEFAULT_MAX_SECONDS:.0f})",
    )
    p.add_argument("--no-memory", action="store_true", help="skip the tracemalloc pass")
    p.add_argument(
        "--output", "-o", default=None, help="also save the Markdown to this file"
    )
    p.add_argument("--sss-path", default=None, help="explicit path to sss.py")
    return p.parse_args(argv)


def main(argv=None) -> int:
    global SECRET_SIZES_USED
    args = parse_args(argv)
    if args.iterations < 1:
        print("--iterations must be >= 1", file=sys.stderr)
        return 2

    sizes = SECRET_SIZES
    if args.sizes:
        wanted = [s.strip().upper() for s in args.sizes.split(",") if s.strip()]
        lookup = {label.upper(): (label, b) for label, b in SECRET_SIZES}
        unknown = [w for w in wanted if w not in lookup]
        if unknown:
            print(
                f"Unknown sizes: {unknown}."
                f"Available: {[label for label, _ in SECRET_SIZES]}",
                file=sys.stderr,
            )
            return 2
        sizes = [lookup[w] for w in wanted]
    SECRET_SIZES_USED = list(sizes)

    configs = CONFIGS
    if args.configs:
        try:
            configs = [
                tuple(int(v) for v in c.split(":")) for c in args.configs.split(",")
            ]
            assert all(len(c) == 2 for c in configs)
        except (ValueError, AssertionError):
            print("--configs must look like 3:2,5:3 (peers:threshold)", file=sys.stderr)
            return 2

    try:
        sss = import_sss(args.sss_path)
        for name in ("split_secret", "reconstruct_secret"):
            if not callable(getattr(sss, name, None)):
                raise ImportError(f"sss module has no callable '{name}'")
    except ImportError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    results: list[Result] = []
    start = time.perf_counter()
    total = len(sizes) * len(configs)
    idx = 0
    for label, size in sizes:
        for n, k in configs:
            idx += 1
            print(
                f"[{idx}/{total}] {label}, {k}-of-{n} ...", file=sys.stderr, flush=True
            )
            res = run_config(
                sss,
                label,
                size,
                n,
                k,
                args.iterations,
                args.max_seconds,
                measure_memory=not args.no_memory,
            )
            print(
                f"    -> {res.status}" + (f" ({res.detail})" if res.detail else ""),
                file=sys.stderr,
                flush=True,
            )
            results.append(res)

    markdown = render_markdown(results, args, sss, time.perf_counter() - start)
    print(markdown)
    if args.output:
        Path(args.output).write_text(markdown, encoding="utf-8")
        print(f"Results saved to {args.output}", file=sys.stderr)

    return 1 if any(r.status == "FAILED" for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
