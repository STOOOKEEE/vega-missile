"""Top GPU kernels of a rocprofv3 kernel_stats.csv: share of GPU time, calls, mean duration."""
import csv
import sys

TOP = 15


def main(path: str) -> None:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    total = sum(float(r["TotalDurationNs"]) for r in rows)
    rows.sort(key=lambda r: float(r["TotalDurationNs"]), reverse=True)
    launches = sum(int(r["Calls"]) for r in rows)
    print(f"GPU kernel time: {total / 1e9:.2f} s over {launches} launches")
    print(f"{'kernel':<34} {'share':>6} {'total s':>8} {'calls':>8} {'mean us':>9}")
    for r in rows[:TOP]:
        name = r["Name"].split("(")[0][:34]
        ns, calls = float(r["TotalDurationNs"]), int(r["Calls"])
        print(f"{name:<34} {100 * ns / total:5.1f}% {ns / 1e9:8.3f} {calls:8d} {ns / calls / 1e3:9.1f}")


if __name__ == "__main__":
    main(sys.argv[1])
