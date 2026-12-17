from flask import Flask, request, jsonify
import numpy as np
from art1 import ART1
from settings import CLUSTERS_PATH, HOST, PORT

app = Flask(__name__)
art1 = ART1(input_size=None, vigilance=0.75, storage_path=CLUSTERS_PATH)


@app.route('/recommend', methods=['POST'])
def recommend():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({'error': 'JSON body is required'}), 400

    input_vec = data.get('input_vector')
    if input_vec is None:
        return jsonify({'error': 'input_vector is required'}), 400
    if art1.input_size is None:
        return jsonify({'error': 'The recommendation model has not been trained yet'}), 503

    try:
        input_vec_np = np.array(input_vec, dtype=int)
        if input_vec_np.ndim != 1 or input_vec_np.size != art1.input_size:
            return jsonify({'error': f'input_vector size must be {art1.input_size}'}), 400
        if not np.isin(input_vec_np, [0, 1]).all():
            return jsonify({'error': 'input_vector must contain only 0 and 1'}), 400
    except (TypeError, ValueError):
        return jsonify({'error': 'Invalid input_vector format'}), 400

    cluster_vec = art1.recommend(input_vec_np)
    if cluster_vec is None:
        return jsonify({'cluster_vector': None})

    return jsonify({'cluster_vector': cluster_vec.tolist()})


if __name__ == '__main__':
    app.run(host=HOST, port=PORT)
