"""Check files, rank-level records and paired results in the H3 evidence bundle."""
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

root = Path(__file__).resolve().parent
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read_lines(name):
    return [json.loads(line) for line in (root / name).read_text().splitlines()]

def read_table(name):
    with (root / name).open(newline="") as f:
        return list(csv.DictReader(f))

def check():
    for line in (root / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ")
        assert digest(root / name) == expected, name
    output = digest(root / "generated.mp4")
    raw = read_lines("raw.jsonl")
    rows = read_table("requests.csv")
    assert len(raw) == len(rows) == 18
    assert json.loads((root / "request.json").read_text())["num_inference_steps"] == 50
    for sample, row in zip(raw, rows):
        world = int(row["usp"])
        widths = ([2, 10, 2] if world == 4 else [1, 5, 1]) if row["case"] == "wide" else ([2] * 7 if world == 4 else [])
        assert widths == sample["executed_widths"]
        route = "native" if widths else "plain"
        assert route == row["route"]
        assert sample["http"]["code"] == "200"
        assert sample["http"]["sha256"] == output == row["response_sha256"]
        assert sample["http"]["bytes"] == (root / "generated.mp4").stat().st_size
        assert sample["http"]["seconds"] == float(row["e2e_s"])
        assert [r["rank"] for r in sample["ranks"]] == list(range(world))
        assert all(r["paths"] == {route: 2500} for r in sample["ranks"])
        if widths:
            assert all(r["verdicts"] and all(r["verdicts"]) for r in sample["ranks"])
        video, audio = sample["streams"]
        assert video["codec_name"] == "h264" and audio["codec_name"] == "aac"
        assert int(video["nb_read_frames"]) == 124 and video["avg_frame_rate"] == "24/1"
        assert int(audio["nb_read_frames"]) > 0
        assert float(audio["start_time"]) == float(video["start_time"]) == 0
        assert abs(float(video["duration"]) - float(audio["duration"])) < .01
        assert math.isclose(max(r["peak"] for r in sample["ranks"]) / 2**30, float(row["peak_allocated_gib"]), abs_tol=.000051)
    warmups = read_lines("diagnostic-routes.jsonl")
    assert sum(r["steps"] == 2 for r in warmups) == 19
    assert sum(r["steps"] == 4 for r in warmups) == 4
    edge, = [r for r in warmups if r["case"] == "edge"]
    assert edge["executed_widths"] == [1, 12, 1]
    assert all(r["paths"].get("native") == 100 and all(r["verdicts"]) for r in edge["ranks"])
    windows = read_table("windows.csv")
    assert len(windows) == 336
    for r in windows:
        assert math.isclose(sum(float(r[key]) for key in ("lead", "fa", "gap", "tail")), float(r["window"]), abs_tol=1e-6)
        assert math.isclose(float(r["a2a"]) - float(r["overlap"]), float(r["visible"]), abs_tol=1e-6)
    for world in ("4", "8"):
        times = {}
        for arm in ("base", "off", "wide"):
            sample = [r for r in rows if r["usp"] == world and r["case"] == arm]
            assert [(r["order"],r["sample"]) for r in sample] == [(o,k) for o in (("forward","reverse") if world == "8" else ("forward",)) for k in ("a-hot","b-hot")]
            t = [float(r["e2e_s"]) for r in sample]
            times[arm] = t
            print(world, arm, "mean, median, maximum (s)", statistics.mean(t), statistics.median(t), max(t))
        for control in ("base", "off"):
            gains = [c - w for c, w in zip(times[control], times["wide"])]
            print(world, control, "minus wide (s)", [round(x, 6) for x in gains], "mean", round(statistics.mean(gains), 6))
    print("Verified", len(raw), "response records and", len(windows), "rank/layer windows")

if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable assertions")
    check()

