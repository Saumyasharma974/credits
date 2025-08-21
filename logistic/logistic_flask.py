# logistic_flask.py
from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle

app = Flask(__name__)
CORS(app)

# Load Logistic Regression model
logreg_model = pickle.load(open("logreg.pkl", "rb"))

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    features = [
        data["company_id"], data["market_cap_musd"], data["debt_to_equity"],
        data["current_ratio"], data["interest_coverage"], data["profit_margin_pct"],
        data["revenue_growth_pct"], data["cash_flow_to_debt"], data["stock_volatility"],
        data["share_price_change_6m_pct"], data["sector_index_growth_pct"],
        data["gdp_growth_country_pct"], data["inflation_rate_pct"], data["interest_rate_pct"],
        data["sentiment_score_news"], data["sentiment_score_transcripts"],
        data["short_term_liquidity_pressure"], data["leverage_velocity"],
        data["default_probability"], data["credit_score"]
    ]
    
    prediction = logreg_model.predict([features])[0]
    prob = logreg_model.predict_proba([features])[0][1]
    
    return jsonify({
        "prediction": int(prediction),
        "probability": float(prob),
        "credit_rating": data["credit_rating"]
    })

if __name__ == "__main__":
    app.run(port=5001)
