# backend/app.py
import os, json, joblib, sqlite3, csv, tempfile
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import numpy as np
from datetime import datetime

app = Flask(__name__)
CORS(app)

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "crop_model.pkl")       # must exist (created by train_model.py)
META_PATH  = os.path.join(HERE, "model_meta.json")      # must exist (created by train_model.py)
DB_PATH    = os.path.join(HERE, "predictions.db")

# Load model & metadata
model = joblib.load(MODEL_PATH)
with open(META_PATH, "r", encoding="utf-8") as f:
    meta = json.load(f)
FEATURES = meta["feature_order"]

# Ensure DB + table exists
def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
    CREATE TABLE IF NOT EXISTS predictions (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      N REAL, P REAL, K REAL,
      temperature REAL, humidity REAL, ph REAL, rainfall REAL,
      recommended_crop TEXT,
      confidence REAL,
      top3 TEXT,
      created_at TEXT
    )
    """)
    conn.commit()
    conn.close()

init_db()

@app.route("/health")
def health():
    return jsonify({"status":"ok"}), 200

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(force=True)
        # Validate/order features
        values = []
        for f in FEATURES:
            if f not in data:
                return jsonify({"error": f"Missing field: {f}"}), 400
            try:
                values.append(float(data[f]))
            except Exception:
                return jsonify({"error": f"Invalid numeric value for {f}"}), 400

        X = np.array([values], dtype=float)
        pred = model.predict(X)[0]

        top3 = None
        confidence = None
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X)[0]
            idx = np.argsort(-proba)[:3]
            classes = list(model.classes_)
            top3 = [{"crop": classes[i], "p": float(proba[i])} for i in idx]
            # confidence for predicted label:
            if pred in classes:
                confidence = float(proba[list(classes).index(pred)])
            else:
                confidence = float(proba[idx[0]])

        # store in DB
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute("""
          INSERT INTO predictions (N,P,K,temperature,humidity,ph,rainfall,recommended_crop,confidence,top3,created_at)
          VALUES (?,?,?,?,?,?,?,?,?,?,?)
        """, (
            values[0],values[1],values[2],values[3],values[4],values[5],values[6],
            str(pred),
            confidence,
            json.dumps(top3),
            datetime.utcnow().isoformat()
        ))
        conn.commit()
        conn.close()

        return jsonify({
            "recommended_crop": str(pred),
            "confidence": confidence,
            "top3": top3
        }), 200

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/history", methods=["GET"])
def history():
    limit = int(request.args.get("limit", 100))
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(f"SELECT id,N,P,K,temperature,humidity,ph,rainfall,recommended_crop,confidence,top3,created_at FROM predictions ORDER BY id DESC LIMIT {limit}")
    rows = c.fetchall()
    conn.close()
    keys = ["id","N","P","K","temperature","humidity","ph","rainfall","prediction","confidence","top3","created_at"]
    items = []
    for r in rows:
        row = dict(zip(keys, r))
        # parse top3 JSON string to actual list
        try:
            row["top3"] = json.loads(row["top3"]) if row["top3"] else None
        except Exception:
            row["top3"] = None
        items.append(row)
    return jsonify({"items": items}), 200


@app.route("/feature-importance", methods=["GET"])
def feature_importance():
    fi = {}
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_.tolist()
        fi = dict(zip(FEATURES, importances))
    return jsonify({"feature_importance": fi}), 200


# Resources: static advice per crop (example). You can extend this JSON
@app.route("/resources", methods=["GET"])
def resources():
    # small hard-coded advice map; you may store in file and load if big
    adv = {
        "rice": {
            "description": "Rice is water-intensive. Best in high rainfall areas.",
            "sowing": "June-July",
            "fertilizer": "Apply NPK as per soil test; start with 100kg N/ha",
        },
        "wheat": {
            "description": "Wheat prefers cool, dry climates.",
            "sowing": "October-November",
            "fertilizer": "Use balanced NPK, potash if needed",
        },
        "maize": {
            "description": "Maize is versatile; needs well-drained soil.",
            "sowing": "March-April",
            "fertilizer": "Starter fertilizer recommended",
        }
    }
    return jsonify(adv), 200


# Export CSV of history (admin)
@app.route("/export", methods=["GET"])
def export_csv():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT id,N,P,K,temperature,humidity,ph,rainfall,recommended_crop,confidence,top3,created_at FROM predictions ORDER BY id DESC")
    rows = c.fetchall()
    conn.close()

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".csv")
    with open(tmp.name, "w", newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(["id","N","P","K","temperature","humidity","ph","rainfall","prediction","confidence","top3","created_at"])
        writer.writerows(rows)

    return send_file(tmp.name, as_attachment=True, download_name="predictions_history.csv")

if __name__ == "__main__":
    app.run(debug=True)
