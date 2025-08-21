# xgb_flask.py
from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle

app = Flask(__name__)
CORS(app)

xgb_model = pickle.load(open("xgb.pkl", "rb"))

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    features = [data["sector"], data["country"], data["credit_rating"]]
    
    prediction = xgb_model.predict([features])[0]
    
    return jsonify({
        "company_name": data["company_name"],
        "prediction": int(prediction)
    })

if __name__ == "__main__":
    app.run(port=5003)
