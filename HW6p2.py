
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize, Bounds, BFGS

# Objective function
#def f(x):
#    x1, x2, x3 = x
#
#    Cmat = 120*x1 + 45*x2 + 15*x3**2
#
#    Cheat = 850/(x1/0.04 + x2/0.025
#                 + 1/(12*np.sqrt(x3 + 0.05)))
#
#    Pgeom = (25*(x1+x2-0.35)**4
#             + 0.5/(x1**2+0.01)
#             + 0.5/(x2**2+0.01))
#
#    return Cmat + Cheat + Pgeom
#
#
## Gradient
#def grad(x):
#    x1, x2, x3 = x
#
#    S = x1/0.04 + x2/0.025 + 1/(12*np.sqrt(x3+0.05))
#
#    q = np.array([
#        25,
#        50,
#        -1 /(24*(x3+0.05)**1.5)
#    ])
#
#    g = np.array([
#        120,
#        45,
#        30*x3
#    ])
#
#    g += -850*q/S**2
#
#    g += 100*(x1+x2-0.35)**3*np.array([1,1,0])
#
#    g += np.array([
#        -x1/(x1**2+0.01)**2,
#        -x2/(x2**2+0.01)**2,
#        0
#    ])
#
#    return g
#
#
## Hessian
#def hess(x):
#    x1, x2, x3 = x
#
#    S = x1/0.04 + x2/0.025 + 1/(12*np.sqrt(x3+0.05))
#
#    q = np.array([
#        25,
#        40,
#        -1/(24*(x3+0.05)**1.5)
#    ])
#
#    HS = np.zeros((3,3))
#    HS[2,2] = 1/(16*(x3+0.05)**2.5)
#
#    H = 1700*np.outer(q,q)/S**3 - 850*HS/S**2
#
#    H[2,2] += 30
#
#    H[:2,:2] += 300*(x1+x2-0.35)**2
#
#    H[0,0] += (3*x1**2-0.01)/(x1**2+0.01)**3
#    H[1,1] += (3*x2**2-0.01)/(x2**2+0.01)**3
#
#    return H
    
    
    
def f(x):
    x1, x2, x3 = x

    Cmat = 120*x1 + 45*x2 + 15*x3**2

    A = x1/0.04 + x2/0.025 + 1/(12*np.sqrt(x3**2+0.05))

    Cheat = 850/A

    Pgeom = 25*(x1+x2-0.35)**4 + 0.5/(x1**2+0.01) + 0.5/(x2**2+0.01)

    return Cmat + Cheat + Pgeom


def grad(x):
    x1, x2, x3 = x

    A = 25*x1 + 40*x2 + 1/(12*np.sqrt(x3**2+0.05))

    u = x1+x2-0.35

    df1 = 120 - 21250/A**2 + 100*u**3 - x1/(x1**2+0.01)**2

    df2 = 45 - 34000/A**2 + 100*u**3 - x2/(x2**2+0.01)**2

    df3 = 30*x3 + 850*x3/(12*(x3**2+0.05)**1.5*A**2)

    return np.array([df1,df2,df3])


def hess(x):
    x1, x2, x3 = x

    A = 25*x1 + 40*x2 + 1/(12*np.sqrt(x3**2+0.05))

    A3 = -x3/(12*(x3**2+0.05)**1.5)

    A33 = (2*x3**2-0.05)/(12*(x3**2+0.05)**2.5)

    u = x1+x2-0.35

    H11 = 1062500/A**3 + 300*u**2 + (3*x1**2-0.01)/(x1**2+0.01)**3

    H22 = 2720000/A**3 + 300*u**2 + (3*x2**2-0.01)/(x2**2+0.01)**3

    H12 = 1700000/A**3 + 300*u**2

    H13 = 42500*A3/A**3

    H23 = 68000*A3/A**3

    H33 = 30 + 1700*A3**2/A**3 - 850*A33/A**2

    return np.array([[H11,H12,H13],
                     [H12,H22,H23],
                     [H13,H23,H33]])




x0 = np.array([0.05, 0.05, 0.50])

bounds = Bounds(
    [1e-8, 1e-8, 0],
    [np.inf, np.inf, np.inf]
)



def solve(method):

    history = []

    def callback(x, state):
        history.append([
            f(x),
            state.tr_radius,
            np.linalg.norm(grad(x))
        ])

    if method == "Analytical Hessian":
        H = hess
    else:
        H = BFGS()

    result = minimize(
        f,
        x0,
        method='trust-constr',
        jac=grad,
        hess=H,
        bounds=bounds,
        callback=callback,
        options={
            'initial_tr_radius': 0.25,
            'gtol': 1e-8,
            'maxiter': 1000,
            'verbose': 0
        }
    )

    return result, history





results = {}

for method in ["Analytical Hessian", "BFGS Hessian"]:

    result, history = solve(method)
    results[method] = (result, history)

    print("\n", method)
    print("------------------------------")
    print("Optimal variables:", result.x)
    print("Minimum cost:", result.fun)
    print("Iterations:", result.nit)
    print("Gradient norm:", np.linalg.norm(grad(result.x)))
    print("Success:", result.success)


# Convergence comparison
plt.figure(figsize=(8,5))

for method, (result, history) in results.items():

    values = [h[0] for h in history]

    plt.plot(values, marker='o', label=method)

plt.xlabel("Iteration")
plt.ylabel("Total Cost")
plt.title("Trust-Region Convergence")
plt.legend()
plt.grid()
plt.show()



plt.figure(figsize=(8,5))

for method, (result, history) in results.items():

    radii = [0.25] + [h[1] for h in history]

    plt.plot(radii, marker='o', label=method)

plt.xlabel("Iteration")
plt.ylabel("Trust Region Radius")
plt.title("Trust Region Radius History")
plt.legend()
plt.grid()
plt.show()


# Gradient convergence
plt.figure(figsize=(8,5))

for method, (result, history) in results.items():

    gradients = [h[2] for h in history]

    plt.semilogy(gradients, marker='o', label=method)

plt.xlabel("Iteration")
plt.ylabel("Gradient Norm")
plt.title("Gradient Convergence")
plt.legend()
plt.grid()
plt.show()
