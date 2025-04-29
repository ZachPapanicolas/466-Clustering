import pandas as pd
import numpy as np

#  Initialize random centers means for k

def ClusterK():
    k   = np.random.normal(loc=3.0, scale=3.5, size = 6)
    k1 = np.matrix( [ k[0],k[1] ])
    k2 = np.matrix( [ k[2],k[3] ])
    k3 = np.matrix( [ k[4],k[5] ])

    return k1,k2,k3


# Load the data:
pr3 = pd.read_csv('pr3.data')

# Get all values in column 1:
X = pr3['X']

# Convert the whole dataset to a Numpy matrix:
A = np.array(pr3)

mu1, mu2, mu3  = ClusterK()

A - mu1
A - mu2
A - mu3

print(mu1)
print(mu2)
print(mu3)

print(X)
print(A)




# Get values associated with row 1:
pr3.iloc[0]

# Use Numpy to compute the L2 norm distance between two points:
x = np.array(pr3.iloc[1])
z = np.array(pr3.iloc[0])
np.linalg.norm(x-z)

# Use Numpy to compute stats over data
m, d = np.shape(pr3)  # Get the size and dimensionality of the dataset
np.sum(pr3['X'])  # Sum of the X column
np.mean(pr3['X']) # Average of the X column
np.std(pr3['X'])  # Standard deviation of the X column

# Numpy's random module may be helpful
p = np.random.choice(range(m), 3, replace=False)  # Choose three 1:m w/o replacement
z = np.random.normal(loc=2.1, scale=0.2, size=4)  # Draw four numbers from N(2.1, 0.2)


# Numpy has an exp function.  So you can compute e^(2) as follows:
np.exp(2)






"""

import sklearn.cluster
import sklearn.metrics
import numpy as np
 
# Make fake two-cluster data
X1  =np.reshape(np.random.normal(size=40, scale=0.5), (20,2)) + [3,3]
X2  =np.reshape(np.random.normal(size=40, scale=0.5), (20,2)) + [-3,-3]
X = np.row_stack((X1, X2))
 
# Run Lloyd's  for k=2 and show the final, learned cluster assignments
kmModel = sklearn.cluster.KMeans(n_clusters=2).fit(X)
print(kmModel.labels_)
 
# Use the data and the assignments to get & print the DB score:
print(sklearn.metrics.davies_bouldin_score(X, kmModel.labels_))






"""
