import numpy as np
from pathlib import Path

class ART1:
    def __init__(self, input_size, vigilance=0.75, storage_path='clusters.npy'):
        self.input_size = input_size
        self.vigilance = vigilance
        self.storage_path = Path(storage_path)
        self.clusters = self._load_clusters()
        if self.clusters:
            stored_input_size = self.clusters[0].size
            if self.input_size is not None and self.input_size != stored_input_size:
                raise ValueError('Stored clusters use a different input vector size.')
            self.input_size = stored_input_size

    def _match(self, input_vec, weight_vec):
        #Вычисляет степень совпадения входа с кластеро
        intersection = np.minimum(input_vec, weight_vec).sum()
        input_sum = input_vec.sum()
        return intersection / input_sum if input_sum > 0 else 0

    def _update_weights(self, weight_vec, input_vec):
        """Обновляет веса кластера"""
        return np.minimum(weight_vec, input_vec)

    def fit(self, data):
        #Обучает ART1 на наборе входов
        for input_vec in data:
            if self.input_size is None:
                self.input_size = input_vec.size
            if input_vec.size != self.input_size:
                raise ValueError('Input vector size does not match the model.')
            matched = False
            for i, weight_vec in enumerate(self.clusters):
                match_score = self._match(input_vec, weight_vec)
                if match_score >= self.vigilance:
                    self.clusters[i] = self._update_weights(weight_vec, input_vec)
                    matched = True
                    break
            if not matched:
                self.clusters.append(np.copy(input_vec))
        self._save_clusters()

    def predict(self, input_vec):
        #Возвращает индекс кластера, куда попадает input_vec, или -1
        for i, weight_vec in enumerate(self.clusters):
            match_score = self._match(input_vec, weight_vec)
            if match_score >= self.vigilance:
                return i
        return -1

    def get_clusters(self):
        return self.clusters

    def _save_clusters(self):
        #Сохраняет кластеры в файл
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(self.storage_path, np.asarray(self.clusters, dtype=np.int8))

    def _load_clusters(self):
        #Загружает кластеры из файла, если он существует
        if self.storage_path.exists():
            return [np.asarray(cluster, dtype=np.int8) for cluster in np.load(self.storage_path, allow_pickle=True)]
        return []

    def clear_clusters(self):
        #Удаляет все кластеры и файл
        self.clusters = []
        if self.storage_path.exists():
            self.storage_path.unlink()

    def recommend(self, input_vec):
        #Возвращает вектор кластера, в который попал input_vec, или None
        if not np.any(input_vec):
            return None
        cluster_index = self.predict(input_vec)
        if cluster_index == -1:
            return None
        return self.clusters[cluster_index]
