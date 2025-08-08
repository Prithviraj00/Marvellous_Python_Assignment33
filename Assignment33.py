import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

def StudentmatCasestudy(datapath):
    df = pd.read_csv(datapath)
    
    print("Data Loaded Successfully")
    print(df.head())
    print(df.shape)
    
    features = ['G1', 'G2', 'G3', 'studytime', 'failures', 'absences']
    df = df[features]
    
    print(df.head())
    
    scaler = StandardScaler()
    x = scaler.fit_transform(df)
    
    model = KMeans(n_clusters=3, init='k-means++',n_init=10,random_state=42)
    y_means = model.fit_predict(x)
    
    print("Values of Y_means")
    print(y_means)
    
    df.loc[:, 'cluster'] = y_means
    
    centers = pd.DataFrame(model.cluster_centers_, columns=features)
    
    highest_g3 = centers['G3'].idxmax()
    lowest_g3 = centers['G3'].idxmin()

    cluster_map = {}
    for idx in centers.index:
        if idx == highest_g3:
            cluster_map[idx] = 'Top Performer'
        elif idx == lowest_g3:
            cluster_map[idx] = 'Struggling'
        else:
            cluster_map[idx] = 'Average'

    df['Performance_Group'] = df['cluster'].map(cluster_map)
    
    print("Cluster Label Distribution: ",df['Performance_Group'].value_counts())
    
    plt.figure(figsize=(10,7))
    sns.scatterplot(data=df, x='G1', y='G3', hue='Performance_Group', palette='Set2')
    plt.title("Student Performance Clusters")
    plt.xlabel("First Grade (G1)")
    plt.ylabel("Final Grade (G3)")
    plt.legend()
    plt.show()
    
def main():
    StudentmatCasestudy("student-mat.csv")

if __name__ == "__main__":
    main()