from flask import Flask, request, jsonify
from rf_predict_fun import predict

app = Flask(__name__)


@app.post('/predict')
def predict_api():
    data = request.get_json()
    if not data or 'text' not in data:
        return jsonify({'error': 'Missing text field in json'}), 400
    result = predict(data)
    return jsonify(result)


if __name__ == '__main__':
    app.run(
        host='0.0.0.0',
        port=8050,
        debug=True
    )
