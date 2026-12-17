import numpy as np
from settings import CLUSTERS_PATH

# Загрузка кластеров
clusters = np.load(CLUSTERS_PATH, allow_pickle=True)

# Просмотр
for i, cluster in enumerate(clusters):
    print(f"Кластер {i}: {cluster}")
