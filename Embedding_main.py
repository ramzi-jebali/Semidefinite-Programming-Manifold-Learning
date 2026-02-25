import numpy as np
import matplotlib.pyplot as plt
import cvxpy as cp
import pickle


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
print("\n\n 5 largest eigenvalues of Xproto:", np.linalg.eigh(Xproto)[0][-5:][::-1]) # print the 5 largest eigenvalues

X60 = solve_SDP(D60)
print("\n\n 5 largest eigenvalues of X60:", np.linalg.eigh(X60)[0][-5:][::-1]) # print the 5 largest eigenvalues

X30 = solve_SDP(D30)
print("\n\n 5 largest eigenvalues of X30:", np.linalg.eigh(X30)[0][-5:][::-1]) # print the 5 largest eigenvalues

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

