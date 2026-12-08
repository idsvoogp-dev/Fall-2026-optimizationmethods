
import numpy as np
import matplotlib.pyplot as plt



def generate_pcb_dataset(seed=42):

    N = 20

    P = np.array([4.0]*4 + [2.0]*6 + [0.5]*10)

    rng = np.random.default_rng(seed)

    C = np.zeros((N, N), dtype=int)

    all_pairs = [(i, j) for i in range(N) for j in range(i+1, N)]

    chosen = rng.choice(len(all_pairs), 35, replace=False)

    weights = rng.integers(1, 6, size=35)

    for idx, w in zip(chosen, weights):
        i, j = all_pairs[idx]
        C[i, j] = w
        C[j, i] = w

    return P, C




N = 20

P, C = generate_pcb_dataset()

coords = np.array([
    [(s % 5) * 10, (s // 5) * 10]
    for s in range(N)
])




def objective(pi):

    pos = coords[pi]

    dx = pos[:, None, 0] - pos[None, :, 0]
    dy = pos[:, None, 1] - pos[None, :, 1]

    d = np.sqrt(dx**2 + dy**2)

    upper = np.triu_indices(N, 1)

    signal = np.sum(C[upper] * d[upper])

    thermal = 5 * np.sum(
        (P[:, None] * P[None, :])[upper] / d[upper]**2
    )

    total = signal + thermal

    return total, signal, thermal




def simulated_annealing():

    rng = np.random.default_rng(123)

    # Random starting arrangement
    pi = rng.permutation(N)

    current_cost, _, _ = objective(pi)

    best_pi = pi.copy()
    best_cost = current_cost

    # Parameters
    T = 20.0
    Tmin = 0.01
    alpha = 0.95
    L = 150

    current_history = []
    best_history = []
    residual_history = []

    iterations = 0
    temperature_levels = 0

    while T > Tmin:

        temperature_levels += 1

        previous_best = best_cost

        for k in range(L):

            # Create a new arrangement
            new_pi = pi.copy()

            i, j = rng.choice(N, 2, replace=False)

            # Swap two chips
            new_pi[i], new_pi[j] = new_pi[j], new_pi[i]

            new_cost, _, _ = objective(new_pi)

            delta = new_cost - current_cost

            # Decide whether to accept new arrangement
            if delta < 0:
                accept = True
            else:
                accept = rng.random() < np.exp(-delta / T)

            if accept:
                pi = new_pi
                current_cost = new_cost

            # Save best arrangement
            if current_cost < best_cost:
                best_cost = current_cost
                best_pi = pi.copy()

            current_history.append(current_cost)
            best_history.append(best_cost)

            iterations += 1

        # Calculate relative residual
        residual = abs(best_cost - previous_best) / max(
            abs(previous_best), 1e-12
        )

        residual_history.append(residual)

        # Lower temperature
        T = alpha * T

    return (best_pi, best_cost, current_history,
            best_history, residual_history,
            iterations, temperature_levels)




results = simulated_annealing()

best_pi = results[0]
best_cost = results[1]
current_history = results[2]
best_history = results[3]
residual_history = results[4]
iterations = results[5]
temperature_levels = results[6]

total, signal, thermal = objective(best_pi)




print("\nSIMULATED ANNEALING RESULTS")

print("\nBest arrangement:")
print(best_pi)

print("\nFinal total cost:", total)
print("Signal routing cost:", signal)
print("Thermal penalty:", thermal)

print("\nTemperature levels:", temperature_levels)
print("Total iterations:", iterations)

print("Final residual:", residual_history[-1])



plt.figure(figsize=(10, 6))

plt.plot(current_history, label="Current Cost", alpha=0.5)
plt.plot(best_history, label="Best Cost", linewidth=2)

plt.xlabel("Iteration")
plt.ylabel("Objective Function Cost")
plt.title("Simulated Annealing Convergence")

plt.legend()
plt.grid()

plt.tight_layout()
plt.savefig("HW1_Convergence.png", dpi=300)
plt.show()




grid = np.zeros((4, 5), dtype=int)

for chip in range(N):

    slot = best_pi[chip]

    row = slot // 5
    col = slot % 5

    grid[row, col] = chip


# Get power ratings for each location
power_grid = P[grid]

fig, ax = plt.subplots(figsize=(9, 6))

im = ax.imshow(power_grid, cmap="RdYlGn_r",
               vmin=0.5, vmax=4.0)

for row in range(4):
    for col in range(5):

        chip = grid[row, col]
        power = P[chip]

        ax.text(col, row,
                f"Chip {chip}\n{power} W",
                ha="center",
                va="center",
                fontsize=10,
                color="black")

ax.set_xticks(range(5))
ax.set_yticks(range(4))

ax.set_xlabel("Column")
ax.set_ylabel("Row")

ax.set_title("Optimized PCB Chip Placement")

plt.colorbar(im, ax=ax, label="Power (Watts)")

plt.tight_layout()
plt.savefig("HW1_PCB_Layout.png", dpi=300)
plt.show()
