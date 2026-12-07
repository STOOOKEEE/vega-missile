"""vm_gemv calls of a rocprofv3 kernel trace grouped by row count: calls, mean and total time."""
import collections
import csv
import sys

ROWS_PER_BLOCK = 4  # GEMV_ROWS_PER_BLOCK: one wave per row, 4 waves per 256-thread block


def main(path: str, kernel: str) -> None:
    groups = collections.defaultdict(list)
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if not r["Kernel_Name"].startswith(kernel):
                continue
            blocks = int(r["Grid_Size_X"]) // int(r["Workgroup_Size_X"])
            ns = int(r["End_Timestamp"]) - int(r["Start_Timestamp"])
            groups[(blocks * ROWS_PER_BLOCK, int(r["Grid_Size_Y"]))].append(ns)
    total = sum(sum(v) for v in groups.values())
    print(f"{kernel}: {total / 1e9:.3f} s in {sum(len(v) for v in groups.values())} calls")
    print(f"{'rows':>8} {'grid y':>6} {'calls':>7} {'mean us':>8} {'total s':>8} {'share':>6}")
    for (rows, gy), v in sorted(groups.items(), key=lambda kv: -sum(kv[1])):
        print(f"{rows:8d} {gy:6d} {len(v):7d} {sum(v) / len(v) / 1e3:8.1f} {sum(v) / 1e9:8.3f} {100 * sum(v) / total:5.1f}%")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "vm_gemv")
