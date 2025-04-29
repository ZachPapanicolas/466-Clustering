import sklearn.cluster
import sklearn.metrics
import pandas as pd
import numpy as np


#  Initialize random centers means for k

def ClusterK():
    k   = np.random.normal(loc=3.0, scale=3.5, size = 8)
    k1 = np.matrix( [ k[0],k[1] ])
    k2 = np.matrix( [ k[2],k[3] ])
    k3 = np.matrix( [ k[4],k[5] ])
    k4 = np.matrix( [ k[6],k[7] ])

    return k1,k2,k3,k4

# Estep and Mstep in one
def Estep(mu1, mu2, mu3, mu4, k, o):
    



    if k == 2:
        mu3 = 0
        mu4 = 0


        col1 = np.exp((1/2 *  o  )**2   *  np.sum(np.square(A - mu1) , axis=1))
        col2 = np.exp((1/2 *  o  )**2  *  np.sum(np.square(A - mu2) , axis=1))

        e1   =  col1/(col1+col2)
        e2   =  col2/(col1+col2)


        mu1 = (e1.T * A) / np.sum(e1, axis = 0)
        mu2 = (e2.T * A) / np.sum(e2, axis = 0)

        return mu1 , mu2 , mu3 , mu4
    
    elif k == 3:
       
        mu4 = 0

        col1 = np.exp((1/2 *  o  )**2  *  np.sum(np.square(A - mu1) , axis=1))
        col2 = np.exp((1/2 *  o  )**2  *  np.sum(np.square(A - mu2) , axis=1))
        col3 = np.exp((1/2 *  o  )**2  *  np.sum(np.square(A - mu3) , axis=1))
        

        e1   =  col1/(col1+col2+col3)
        e2   =  col2/(col1+col2+col3)
        e3   =  col3/(col1+col2+col3)


        mu1 = (e1.T * A) / np.sum(e1, axis = 0)
        mu2 = (e2.T * A) / np.sum(e2, axis = 0)
        mu3 = (e3.T * A) / np.sum(e3, axis = 0)

        return mu1, mu2, mu3, mu4
    
    elif k == 4:

        col1 = np.exp((1/2 *  o  )**2  *  np.sum(np.square(A - mu1) , axis=1))
        col2 = np.exp((1/2 *  o  )**2  *  np.sum(np.square(A - mu2) , axis=1))
        col3 = np.exp((1/2 *  o  )**2  *  np.sum(np.square(A - mu3) , axis=1))
        col4 = np.exp((1/2 *  o  )**2  *  np.sum(np.square(A - mu4) , axis=1))

        e1   =  col1/(col1+col2+col3+col4)
        e2   =  col2/(col1+col2+col3+col4)
        e3   =  col3/(col1+col2+col3+col4)
        e4   =  col4/(col1+col2+col3+col4)



        mu1 = (e1.T * A) / np.sum(e1, axis = 0)
        mu2 = (e2.T * A) / np.sum(e2, axis = 0)
        mu3 = (e3.T * A) / np.sum(e3, axis = 0)
        mu4 = (e4.T * A) / np.sum(e4, axis = 0)

        return mu1, mu2, mu3, mu4



# Run it through the K then into the standard deviation o and finally multiple run of clustering at that deviation.
def Test():
    
    for k in range(2,5):
       o = .5
       while o <= 2:
           
            mu1, mu2, mu3,  mu4 = ClusterK()
            print( "k = " , k , " Standard Deviation = ", o )
            for j in range (1,5):
                mu1,mu2,mu3,mu4=  Estep(mu1, mu2, mu3, mu4, k, o)
                print(mu1,mu2,mu3,mu4)
                
            o =  o * 2
            



# Load the data:
pr3 = pd.read_csv('pr3.data')



# Convert the whole dataset to a Numpy matrix:
A = np.array(pr3)

Test()

kmModel = sklearn.cluster.KMeans(n_clusters=2).fit(A)

# Use the data and the assignments to get & print the DB score:

print("The Davies bouldin score for cluster k = 2 is  " ,sklearn.metrics.davies_bouldin_score(A, kmModel.labels_))

kmModel = sklearn.cluster.KMeans(n_clusters=3).fit(A)
print("The Davies bouldin score for cluster k = 3 is  " ,sklearn.metrics.davies_bouldin_score(A, kmModel.labels_))
# Use the data and the assignments to get & print the DB score:


kmModel = sklearn.cluster.KMeans(n_clusters=4).fit(A)

 
# Use the data and the assignments to get & print the DB score:
print("The Davies bouldin score for cluster k = 4 is  " ,sklearn.metrics.davies_bouldin_score(A, kmModel.labels_))