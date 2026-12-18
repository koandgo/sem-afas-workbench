"""Score their v4 (unmodified, official cv5 folds, their replay: margin frames served) on the benchmark's 2,000 standard
starts at 25 images, beside BO-Focus under the same released rules (outputs/released50/ours_raw.json).
Checks both cover exactly the starts in outputs/fixed_starts_50.csv. Mean ± SD between the 40 samples; paired bootstrap."""
import csv, json, collections
import numpy as np
S = [(r["volume_id"], int(r["off_z"]), int(r["off_x"]), int(r["off_y"])) for r in csv.DictReader(open("outputs/fixed_starts_50.csv"))]
order = {(r["volume_id"], int(r["order"])): (int(r["off_z"]), int(r["off_x"]), int(r["off_y"])) for r in csv.DictReader(open("outputs/fixed_starts_50.csv"))}
V = [r for f in range(5) for r in csv.DictReader(open(f"outputs/v4_inner/v4_std50_f{f}.csv"))]
assert sorted((r["volume_id"], *order[(r["volume_id"], int(r["order"]))]) for r in V) == sorted(S), "v4 starts differ"
O = json.load(open("outputs/released50/ours_raw.json"))
assert sorted((f"vol_{r['sample']:02d}", *r["start"]) for r in O) == sorted(S), "BO-Focus starts differ"
print("both cover the same", len(S), "starts; v4 outcomes:", dict(collections.Counter(r["outcome"] for r in V)))
per = lambda rows, vid, ok, n: ([100 * np.mean([ok(r) for r in rows if vid(r) == v]) for v in range(1, 41)], [np.mean([n(r) for r in rows if vid(r) == v]) for v in range(1, 41)])
A = np.array(per(V, lambda r: int(r["volume_id"][-2:]), lambda r: r["outcome"] == "success", lambda r: int(r["images"]))).T
B = np.array(per(O, lambda r: r["sample"], lambda r: r["right"], lambda r: r["images"])).T
fmt = lambda m: f"{m[:, 0].mean():5.1f} ± {m[:, 0].std(ddof=1):4.1f}% in {m[:, 1].mean():4.1f} ± {m[:, 1].std(ddof=1):3.1f} images"
d = B - A; c = np.percentile(d[np.random.default_rng(0).integers(40, size=(20000, 40))].mean(1), [2.5, 97.5], axis=0)
out = ["Released rules, 2,000 standard starts, 25 images, mean ± SD between the 40 samples",
       f"  BO-Focus (brightness left in)  {fmt(B)}", f"  v4 (as published, cv5 folds)  {fmt(A)}",
       f"  BO-Focus minus v4: {d[:, 0].mean():+.1f} points ({c[0][0]:+.1f} to {c[1][0]:+.1f}), {d[:, 1].mean():+.2f} images "
       f"({c[0][1]:+.2f} to {c[1][1]:+.2f}); better on {(d[:, 0] > 0).sum()}, worse on {(d[:, 0] < 0).sum()} samples"]
print("\n".join(out)); open("outputs/released50/v4_std50.txt", "w", encoding="utf-8").write("\n".join(out) + "\n")
