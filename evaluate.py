import csv
import matplotlib.pyplot as plt

def load(path):
    with open(path) as f:
        return [(float(r["sec"]), r["dir"]) for r in csv.DictReader(f)]

prog = load("results/count_events.csv")
hand = load("results/hand_events.csv")

def acc(p, h):
    return max(0, 1 - abs(p - h) / h) * 100 if h else 0

rows = []
for d in ["in", "out", "all"]:
    p = len(prog) if d == "all" else sum(1 for e in prog if e[1] == d)
    h = len(hand) if d == "all" else sum(1 for e in hand if e[1] == d)
    rows.append({"dir": d, "program": p, "hand": h, "accuracy_%": round(acc(p, h), 1)})
    print(f"{d:4} program {p:3}  hand {h:3}  accuracy {acc(p, h):.1f}%")

with open("results/evaluate.csv", "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=rows[0].keys())
    wr.writeheader()
    wr.writerows(rows)

fig, ax = plt.subplots(1, 2, figsize=(12, 4))

# bars: program vs hand
labels = [r["dir"] for r in rows]
x = range(len(labels))
b1 = ax[0].bar([i - 0.2 for i in x], [r["program"] for r in rows], 0.4, label="program", color="steelblue")
b2 = ax[0].bar([i + 0.2 for i in x], [r["hand"] for r in rows], 0.4, label="hand count", color="gray")
ax[0].bar_label(b1)
ax[0].bar_label(b2)
ax[0].set_xticks(list(x), labels)
ax[0].set_title("Program vs hand count")
ax[0].legend()
ax[0].margins(y=0.15)

# lines: total over time
def running(events):
    times = sorted(e[0] for e in events)
    return [0] + times, list(range(len(times) + 1))

for events, name, color in [(prog, "program", "steelblue"), (hand, "hand count", "gray")]:
    t, c = running(events)
    ax[1].step(t, c, where="post", label=name, color=color)
ax[1].set_xlabel("time (s)")
ax[1].set_ylabel("crossings so far")
ax[1].set_title("Crossings over time")
ax[1].legend()

plt.tight_layout()
plt.savefig("results/evaluate.png", dpi=150)