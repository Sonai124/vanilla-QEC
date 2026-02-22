import json
import subprocess
import matplotlib.pyplot as plt

# Run a small experiment and parse JSON lines
cmd = ["vanilla-qec-run", "--n", "5", "--shots", "200", "--maxiter", "30", "--reps", "1"]
proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
rows = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]

p = [r["p"] for r in rows]
qaoa = [r["qaoa_LER"] for r in rows]
exact = [r["exact_LER"] for r in rows]

plt.plot(p, qaoa, marker="o", label="QAOA")
plt.plot(p, exact, marker="s", linestyle="--", label="Exact")
plt.xlabel("Physical bit-flip rate p")
plt.ylabel("Logical error rate (LER)")
plt.yscale("log")
plt.grid(True)
plt.legend()
plt.show()
