import numpy as np
import time
from multiprocessing import Pool
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from collections import Counter

from utils import load_data, vectorize

# -------------------------
# Parallel KMeans
# -------------------------
def kmeans_chunk(chunk, k):
    model = KMeans(n_clusters=k, random_state=42)
    model.fit(chunk)
    return model.cluster_centers_

def parallel_kmeans(X, k=4, n_processes=2):
    import multiprocessing

#Data Splitting
    data = X.toarray()
    chunks = np.array_split(data, n_processes)

    ctx = multiprocessing.get_context("spawn")  # 🔥 IMPORTANT

    with ctx.Pool(n_processes) as pool:
        centers = pool.starmap(kmeans_chunk, [(chunk, k) for chunk in chunks])

    all_centers = np.vstack(centers)

    final_model = KMeans(n_clusters=k, random_state=42)
    final_model.fit(all_centers)

    return final_model

# -------------------------
# Top skills per cluster 🔥
# -------------------------
def get_top_skills_per_cluster(df, labels, top_n=5):
    df['Cluster'] = labels
    result = {}

    for cluster in sorted(df['Cluster'].unique()):
        text = " ".join(df[df['Cluster'] == cluster]['skills'])
        words = text.split()

        result[cluster] = Counter(words).most_common(top_n)

    return result

# -------------------------
# Visualization
# -------------------------
def plot_clusters(X, labels):
    X_dense = X.toarray()
    pca = PCA(n_components=2)
    X_2d = pca.fit_transform(X_dense)

    plt.scatter(X_2d[:, 0], X_2d[:, 1], c=labels)
    plt.title("Cluster Visualization (PCA)")
    plt.xlabel("Component 1")
    plt.ylabel("Component 2")
    plt.show()

def plot_speedup(processes, times):
    plt.plot(processes, times, marker='o')
    plt.xlabel("Processes")
    plt.ylabel("Time (sec)")
    plt.title("Parallel Speedup")
    plt.grid()
    plt.show()

# -------------------------
# MAIN RUN
# -------------------------
def run():
    df = load_data("data/jobs.csv")
    X, _ = vectorize(df['text'])

    # Performance test
    processes = [1, 2, 4]
    times = []

    for p in processes:
        start = time.time()
        parallel_kmeans(X, n_processes=p)
        t = time.time() - start
        times.append(t)
        print(f"{p} processes → {t:.3f}s")

    # Final clustering
    model = parallel_kmeans(X, k=4, n_processes=2)
    labels = model.predict(X)

    # Evaluation
    score = silhouette_score(X, labels)
    print("\nSilhouette Score:", round(score, 3))

    # Top skills 🔥
    top_skills = get_top_skills_per_cluster(df, labels)

    print("\nTop Skills per Cluster:")
    for cluster, skills in top_skills.items():
        print(f"\nCluster {cluster}:")
        for skill, count in skills:
            print(f"{skill} ({count})")

    # Visualizations
    plot_clusters(X, labels)
    plot_speedup(processes, times)

    return df, labels, processes, times, score, top_skills

if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()  # 🔥 Windows fix
    run()