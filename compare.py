import csv
import matplotlib.pyplot as plt

REAL = None   # put your hand count here, e.g. REAL = 110

names = ["bytetrack", "botsort", "my_tracker"]

fig, ax = plt.subplots(1, 2, figsize=(12, 4))

for name in names:
    with open(f"results/track_{name}.csv") as f:
        rows = list(csv.DictReader(f))

    sec = [float(r["sec"]) for r in rows]
    people = [int(r["people"]) for r in rows]
    ids = [int(r["ids"]) for r in rows]

    ax[0].plot(sec, people, label=name)
    ax[1].plot(sec, ids, label=f"{name} ({ids[-1]})")

    print(f"{name}: people in frame avg {sum(people) / len(people):.0f}, "
          f"max {max(people)}, ids {ids[-1]}")

ax[0].set_title("People in frame")
ax[0].set_xlabel("time (s)")
ax[0].legend()

if REAL:
    ax[1].axhline(REAL, color="red", linestyle="--", label=f"real (hand count) {REAL}")
ax[1].set_title("IDs given out (fewer = fewer ID switches)")
ax[1].set_xlabel("time (s)")
ax[1].legend()

plt.tight_layout()
plt.savefig("results/compare_trackers.png", dpi=150)