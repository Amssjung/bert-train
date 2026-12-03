from flask import Flask, request, jsonify
from predictor import predict

app = Flask(__name__)


@app.post('/predict')
def predict_api():
    data = request.get_json()
    result = predict(data)
    return jsonify(result)


if __name__ == '__main__':
    app.run(
        host='0.0.0.0',
        port=8090,
    )
