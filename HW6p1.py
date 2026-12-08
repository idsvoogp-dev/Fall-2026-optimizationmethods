
import numpy as np
import matplotlib.pyplot as plt

# Objective function
def P(z):
    d, t = z
    return 50/d - d/np.tan(t) + 2*d/np.sin(t)

# Gradient
def grad(z):
    d, t = z
    return np.array([
        -50/d**2 - 1/np.tan(t) + 2/np.sin(t),
        d*(1-2*np.cos(t))/np.sin(t)**2
    ])

# Hessian
def hess(z):
    d, t = z
    a = 100/d**3
    b = (1-2*np.cos(t))/np.sin(t)**2
    c = 2*d*(1-np.cos(t)+np.cos(t)**2)/np.sin(t)**3
    return np.array([[a,b],[b,c]])


def dogleg(g,H,D):
    if np.min(np.linalg.eigvalsh(H)) <= 0:
        return -D*g/np.linalg.norm(g)

    pB = -np.linalg.solve(H,g)

    if np.linalg.norm(pB) <= D:
        return pB

    alpha = (g@g)/(g@H@g)
    pU = -alpha*g

    if np.linalg.norm(pU) >= D:
        return -D*g/np.linalg.norm(g)

    v = pB-pU
    a = v@v
    b = 2*(pU@v)
    c = pU@pU-D**2

    tau = (-b+np.sqrt(b**2-4*a*c))/(2*a)

    return pU+tau*v

# Trust Region method
def trust_region(D0):
    z = np.array([4.0,np.pi/4])
    D = D0
    history = []
    plots = []

    for k in range(100):
        g = grad(z)
        H = hess(z)

        if np.linalg.norm(g) < 1e-6:
            break

        p = dogleg(g,H,D)

        predicted = -(g@p)-0.5*(p@H@p)
        znew = z+p

        if predicted <= 0 or znew[0] <= 0 or not (0 < znew[1] < np.pi/2):
            rho = -np.inf
        else:
            rho = (P(z)-P(znew))/predicted

        if k < 2:
            plots.append((z.copy(),p.copy(),D,g.copy(),H.copy()))

        if rho < 0.25:
            D = D/4
        elif rho > 0.75 and np.linalg.norm(p) >= 0.9*D:
            D = min(2*D,4.0)

        if rho > 0.1:
            z = znew

        history.append([k+1,z[0],np.degrees(z[1]),P(z),D])

    return z,history,plots


results = {}

for D0 in [0.5,1.0]:
    z,history,plots = trust_region(D0)
    results[D0] = (z,history,plots)

    print("\nInitial radius:",D0)
    print("Depth:",z[0])
    print("Angle:",np.degrees(z[1]))
    print("Minimum perimeter:",P(z))
    print("Iterations:",len(history))

# Convergence plot
for D0,(z,h,plots) in results.items():
    plt.plot([x[0] for x in h],
             [x[3] for x in h],
             marker='o',label=f"Delta = {D0}")

plt.xlabel("Iteration")
plt.ylabel("Wetted Perimeter")
plt.title("Trust Region Convergence")
plt.legend()
plt.grid()
plt.show()


for D0,(z,h,plots) in results.items():
    plt.plot([0]+[x[0] for x in h],
             [D0]+[x[4] for x in h],
             marker='o',label=f"Delta = {D0}")

plt.xlabel("Iteration")
plt.ylabel("Trust Region Radius")
plt.title("Trust Region Radius History")
plt.legend()
plt.grid()
plt.show()


for D0,(z,h,plots) in results.items():
    fig,ax = plt.subplots(2,2,figsize=(10,8))

    for i,(z,p,D,g,H) in enumerate(plots):
        d,t = z

        ds = np.linspace(max(0.1,d-1.3*D),d+1.3*D,100)
        ts = np.linspace(max(0.05,t-1.3*D),
                         min(np.pi/2-0.05,t+1.3*D),100)

        X,Y = np.meshgrid(ds,ts)
        F = P(np.array([X,Y]))

        dx = X-d
        dy = Y-t

        Q = P(z)+g[0]*dx+g[1]*dy
        Q += 0.5*(H[0,0]*dx**2+2*H[0,1]*dx*dy+H[1,1]*dy**2)

        for j,Z in enumerate([F,Q]):
            a = ax[i,j]
            a.contour(X,Y,Z,levels=20)
            a.add_patch(plt.Circle((d,t),D,fill=False,color='red'))
            a.plot(d,t,'ro')
            a.plot(d+p[0],t+p[1],'kx')
            a.set_xlabel("Depth (m)")
            a.set_ylabel("Angle (rad)")
            a.set_title(["Actual Function","Quadratic Model"][j]
                        + f" - Iteration {i+1}")

    plt.suptitle(f"Initial Delta = {D0}")
    plt.tight_layout()
    plt.show()
