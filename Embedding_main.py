import numpy as np
import matplotlib.pyplot as plt
import cvxpy as cp
import pickle
from matplotlib import rcParams
from mpl_toolkits.mplot3d import Axes3D


def solve_SDP(D):
    n = len(D)
    col_ones = np.ones((n,1))

    X = cp.Variable((n,n), symmetric=True) 
    f = -cp.trace(X)
    obj = cp.Minimize(f)

    constraints = [
        col_ones.T @ X @ col_ones == 0,
        X >> 0
    ]
    for i in range(n):
        for j in range(i):
            constraints.append(X[i, i] + X[j, j] - 2 * X[i, j] == D[i, j])

    pb = cp.Problem(obj, constraints)
    pb.solve(verbose=True) # verbose=True to see the solver output (number of iterations, etc.)

    if pb.status != cp.OPTIMAL:
        print("Warning! Status:", pb.status)
    else:
        print("Problem solved. Optimal value f* = ", pb.value)

    return X.value

def post_and_plot(X):

    [v, V] = np.linalg.eig(X)
    print("The leading eigenvalues are: ", v[0:5])
    #print(V[0])
    x = np.sqrt(v[0]) * V[:,0]
    y = np.sqrt(v[1]) * V[:,1]
    z = np.sqrt(v[2]) * V[:,2]

    fig = plt.figure()
    ax = plt.axes(projection='3d')
    ax.plot3D(x, y, z, 'C0')

    ax.axis('equal')
    plt.show()

    return x,y,z

with open('Distance_matrices.pkl', 'rb') as f:
    Dproto, D60, D30, D15, D = pickle.load(f)

# Dproto is the distance matrix for the prototype curve, 
# D60, D30, D15 are the distance matrices for the curves with 60, 30, 15 points respectively,
# D is the distance matrix for the curve with 100 points.

Xproto = solve_SDP(Dproto)
post_and_plot(Xproto)

# X60 = solve_SDP(D60)
# post_and_plot(X60)

# X30 = solve_SDP(D30)
# post_and_plot(X30)

def solve_SDP_Bernoulli_sparsification(D, p):
    n = len(D)
    col_ones = np.ones((n,1))

    X = cp.Variable((n,n), symmetric=True) 
    f = -cp.trace(X)
    obj = cp.Minimize(f)

    constraints = [
        col_ones.T @ X @ col_ones == 0,
        X >> 0
    ]
    for i in range(n):
        for j in range(i):
            if np.random.binomial(n=1, p=p) == 1:
                constraints.append(X[i, i] + X[j, j] - 2 * X[i, j] == D[i, j])

    pb = cp.Problem(obj, constraints)
    pb.solve(verbose=True) # verbose=True to see the solver output (number of iterations, etc.)

    if pb.status != cp.OPTIMAL:
        print("Warning! Status:", pb.status)
    else:
        print("Problem solved. Optimal value f* = ", pb.value)

    return X.value

def solve_SDP_douglas_rachford(D, eps=1e-1, iter=100, maxiter = 100):
    print("\nRunning Douglas-Rachford...")

    n = len(D)
    col_ones = np.ones((n,1))

    X = cp.Variable((n,n), symmetric=True) 
    Z = cp.zeros((n,n))            

    
    return X.value


#fit a sphere to X,Y, and Z data points
# returns the radius and center points of
# the best fit sphere
 
def sphereFit(spX,spY,spZ):
# Assemble the A matrix
    spX = np.array(spX)
    spY = np.array(spY)
    spZ = np.array(spZ)
    A = np.zeros((len(spX),4))
    A[:,0] = spX*2
    A[:,1] = spY*2
    A[:,2] = spZ*2
    A[:,3] = 1
    # Assemble the f matrix
    f = np.zeros((len(spX),1))
    f[:,0] = (spX*spX) + (spY*spY) + (spZ*spZ)
    C, residules, rank, singval = np.linalg.lstsq(A,f)
    # solve for the radius
    t = (C[0]*C[0])+(C[1]*C[1])+(C[2]*C[2])+C[3]
    radius = np.sqrt(t)

    return radius, C[0], C[1], C[2]




rcParams['font.family'] = 'serif'
# 3D plot of the

correctX, correctY, correctZ = post_and_plot(Xproto)

r, x0, y0, z0 = sphereFit(correctX,correctY,correctZ)
u, v = np.mgrid[0:2*np.pi:20j, 0:np.pi:10j]
x=np.cos(u)*np.sin(v)*r
y=np.sin(u)*np.sin(v)*r
z=np.cos(v)*r
x = x + x0
y = y + y0
z = z + z0
# 3D plot of Sphere
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.scatter(correctX, correctY, correctZ, zdir='z', s=20,
c='b',rasterized=True)
ax.plot_wireframe(x, y, z, color="r")
ax.set_aspect('equal')
ax.set_xlim3d(-35, 35)
ax.set_ylim3d(-35,35)
ax.set_zlim3d(-70,0)
ax.set_xlabel('$x$ (mm)',fontsize=16)
ax.set_ylabel('\n$y$ (mm)',fontsize=16)
zlabel = ax.set_zlabel('\n$z$ (mm)',fontsize=16)
plt.show()
plt.savefig('steelBallFitted.pdf', format='pdf', dpi=300,
bbox_extra_artists=[zlabel], bbox_inches='tight')