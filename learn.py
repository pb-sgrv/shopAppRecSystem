from art1 import ART1
import numpy as np
import json
from settings import CLUSTERS_PATH, get_user_views_path

def main():
    json_path = get_user_views_path()

    # Загрузка данных
    with json_path.open('r', encoding='utf-8') as f:
        user_data = json.load(f)

    # Преобразуем productViews в список numpy-векторов
    vectors = [np.array(user['productViews'], dtype=np.int8) for user in user_data]
    if not vectors:
        raise ValueError('No user view vectors found in the export file.')

    input_size = len(vectors[0])
    if any(vector.ndim != 1 or len(vector) != input_size for vector in vectors):
        raise ValueError('All user view vectors must have the same length.')
    if any(not np.isin(vector, [0, 1]).all() for vector in vectors):
        raise ValueError('User view vectors must contain only 0 and 1.')

    # Инициализация ART1
    model = ART1(input_size=input_size, vigilance=0.75, storage_path=CLUSTERS_PATH)

    # Обучение
    model.fit(vectors)

    # Вывод информации
    print(f'Обучено кластеров: {len(model.get_clusters())}')


if __name__ == "__main__":
    main()
