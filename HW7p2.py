
import numpy as np
import matplotlib.pyplot as plt



def rastrigin(x, y):

    return (20 + x**2 - 10*np.cos(2*np.pi*x)
            + y**2 - 10*np.cos(2*np.pi*y))




def simulated_annealing(start, seed=123):

    rng = np.random.default_rng(seed)

    # Starting point
    x, y = start

    current_cost = rastrigin(x, y)

    best_x = x
    best_y = y
    best_cost = current_cost

    # Parameters
    T = 15.0
    Tmin = 1e-5
    alpha = 0.97
    L = 100


    current_history = []
    best_history = []
    residual_history = []

    iterations = 0
    temperature_levels = 0

    while T > Tmin:

        temperature_levels += 1

        previous_best = best_cost

        for i in range(L):

            # Generate a new neighboring solution
            new_x = x + rng.normal(0, 0.5)
            new_y = y + rng.normal(0, 0.5)

            # Keep solution inside search range
            new_x = np.clip(new_x, -5.12, 5.12)
            new_y = np.clip(new_y, -5.12, 5.12)

            new_cost = rastrigin(new_x, new_y)

            delta = new_cost - current_cost


            if delta < 0:
                accept = True
            else:
                accept = rng.random() < np.exp(-delta / T)

            if accept:

                x = new_x
                y = new_y
                current_cost = new_cost

            # Save best solution
            if current_cost < best_cost:

                best_x = x
                best_y = y
                best_cost = current_cost

            current_history.append(current_cost)
            best_history.append(best_cost)

            iterations += 1

        # Calculate relative residual
        residual = abs(best_cost - previous_best) / max(
            abs(previous_best), 1e-12
        )

        residual_history.append(residual)

        # Cool temperature
        T = alpha * T

    return (best_x, best_y, best_cost,
            current_history, best_history,
            residual_history, iterations,
            temperature_levels)




starting_points = [
    (-1.7, 0.8),
    (4.1, -3.8)
]

results = []

for i, start in enumerate(starting_points):

    result = simulated_annealing(start, seed=123+i)

    results.append(result)

    print("\nSTARTING POINT:", start)

    print("Best x:", result[0])
    print("Best y:", result[1])
    print("Best function value:", result[2])

    print("Iterations:", result[6])
    print("Temperature levels:", result[7])

    print("Final residual:", result[5][-1])




for i, result in enumerate(results):

    plt.figure(figsize=(10, 6))

    plt.plot(result[3], label="Current Cost", alpha=0.5)
    plt.plot(result[4], label="Best Cost", linewidth=2)

    plt.xlabel("Iteration")
    plt.ylabel("Function Value")

    plt.title("Rastrigin Convergence - Starting Point " + str(i+1))

    plt.legend()
    plt.grid()

    plt.tight_layout()

    plt.savefig("HW2_Convergence_" + str(i+1) + ".png")

    plt.show()




x_values = np.linspace(-5.12, 5.12, 150)
y_values = np.linspace(-5.12, 5.12, 150)

X, Y = np.meshgrid(x_values, y_values)

Z = rastrigin(X, Y)

fig = plt.figure(figsize=(10, 7))

ax = fig.add_subplot(111, projection="3d")

ax.plot_surface(X, Y, Z, cmap="viridis")

ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("f(x,y)")

ax.set_title("3D Rastrigin Function")

plt.tight_layout()
plt.savefig("HW2_3D.png")
plt.show()




plt.figure(figsize=(9, 7))

contour = plt.contourf(X, Y, Z, levels=50, cmap="viridis")

plt.colorbar(contour, label="Function Value")

plt.xlabel("X")
plt.ylabel("Y")

plt.title("Rastrigin Function Contour Plot")

# Show global minimum
plt.scatter(0, 0, color="red", marker="*", s=150,
            label="Global Minimum (0,0)")

# Show starting points
for i, start in enumerate(starting_points):

    plt.scatter(start[0], start[1], marker="x",
                s=100, label="Starting Point " + str(i+1))

# Show optimized solutions
for i, result in enumerate(results):

    plt.scatter(result[0], result[1], marker="o",
                s=70, edgecolors="white",
                label="Solution " + str(i+1))

plt.legend()

plt.tight_layout()
plt.savefig("HW2_Contour.png")
plt.show()
