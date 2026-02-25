import numpy as np
import matplotlib.pyplot as plt
import cvxpy as cp
import pickle


def solve_SDP(D):
    n = len(D)

    # Code your SDP solver here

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



