"""
CropVision AI - Flask Application
----------------------------------
Real ML-powered agriculture platform: soil analysis, disease detection,
pesticide & fertilizer recommendation, and yield prediction — backed by
scikit-learn models trained in train_models.py. Includes a SQLite-backed
login system and the "Farmer Friend" rule-based chatbot.

Run:
    pip install -r requirements.txt
    python3 train_models.py     # trains & saves models (only needed once)
    python3 app.py
Then open http://127.0.0.1:5000
"""
import os
import sqlite3
import joblib
import numpy as np
from datetime import datetime
from flask import Flask, render_template, request, redirect, url_for, session, flash, jsonify
from werkzeug.security import generate_password_hash, check_password_hash

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MANUAL_MODELS_DIR = os.path.join(BASE_DIR, "ml models")
LEGACY_MODELS_DIR = os.path.join(BASE_DIR, "models")
DB_PATH = os.path.join(BASE_DIR, "cropvision.db")

app = Flask(__name__)
app.secret_key = "cropvision-ai-dev-secret-key-change-in-production"

# ---------------------------------------------------------------------
# Load trained models once at startup
# ---------------------------------------------------------------------
def load_models():
    m = {}

    # Prefer the hand-created artifacts from the "ml models" folder.
    m["soil_model"] = joblib.load(os.path.join(MANUAL_MODELS_DIR, "soil_fertility_model.pkl"))
    m["soil_le"] = joblib.load(os.path.join(LEGACY_MODELS_DIR, "soil_label_encoder.pkl"))

    m["disease_model"] = joblib.load(os.path.join(MANUAL_MODELS_DIR, "crop_disease_model.pkl"))
    m["disease_le"] = joblib.load(os.path.join(LEGACY_MODELS_DIR, "disease_label_encoder.pkl"))

    m["pesticide_model"] = joblib.load(os.path.join(MANUAL_MODELS_DIR, "pesticide.pkl"))
    m["pesticide_enc"] = joblib.load(os.path.join(LEGACY_MODELS_DIR, "pesticide_encoders.pkl"))

    m["fertilizer_model"] = joblib.load(os.path.join(MANUAL_MODELS_DIR, "fertilizer.pkl"))
    m["fertilizer_enc"] = joblib.load(os.path.join(LEGACY_MODELS_DIR, "fertilizer_encoders.pkl"))

    m["yield_model"] = joblib.load(os.path.join(MANUAL_MODELS_DIR, "yield.pkl"))
    m["yield_enc"] = joblib.load(os.path.join(LEGACY_MODELS_DIR, "yield_encoders.pkl"))
    return m

try:
    ML = load_models()
    MODELS_LOADED = True
except FileNotFoundError:
    ML = {}
    MODELS_LOADED = False

CROPS = ["Wheat", "Rice", "Maize", "Cotton", "Sugarcane", "Potato", "Tomato", "Soybean"]
SOIL_TYPES = ["Sandy", "Loamy", "Clayey", "Black", "Red"]


# ---------------------------------------------------------------------
# Database helpers
# ---------------------------------------------------------------------
def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            module TEXT NOT NULL,
            input_summary TEXT NOT NULL,
            result TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users (id)
        )
    """)
    conn.commit()
    conn.close()


def log_prediction(user_id, module, input_summary, result):
    conn = get_db()
    conn.execute(
        "INSERT INTO predictions (user_id, module, input_summary, result, created_at) VALUES (?,?,?,?,?)",
        (user_id, module, input_summary, result, datetime.now().strftime("%Y-%m-%d %H:%M")),
    )
    conn.commit()
    conn.close()


def login_required(view):
    from functools import wraps
    @wraps(view)
    def wrapped(*args, **kwargs):
        if "user_id" not in session:
            flash("Please login to continue.", "warning")
            return redirect(url_for("login"))
        return view(*args, **kwargs)
    return wrapped


@app.context_processor
def inject_globals():
    return {"current_user_name": session.get("user_name"), "logged_in": "user_id" in session}


# ---------------------------------------------------------------------
# Public pages
# ---------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        if not name or not email or not password:
            flash("Sabhi fields bharna zaroori hai.", "error")
            return redirect(url_for("register"))

        conn = get_db()
        existing = conn.execute("SELECT id FROM users WHERE email=?", (email,)).fetchone()
        if existing:
            conn.close()
            flash("Is email se account pehle se maujood hai. Login karein.", "error")
            return redirect(url_for("login"))

        conn.execute(
            "INSERT INTO users (name, email, password_hash, created_at) VALUES (?,?,?,?)",
            (name, email, generate_password_hash(password), datetime.now().strftime("%Y-%m-%d %H:%M")),
        )
        conn.commit()
        conn.close()
        flash("Account ban gaya! Ab login karein.", "success")
        return redirect(url_for("login"))

    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        conn = get_db()
        user = conn.execute("SELECT * FROM users WHERE email=?", (email,)).fetchone()
        conn.close()

        if user and check_password_hash(user["password_hash"], password):
            session["user_id"] = user["id"]
            session["user_name"] = user["name"]
            flash(f"Welcome back, {user['name']}!", "success")
            return redirect(url_for("dashboard"))

        flash("Email ya password galat hai.", "error")
        return redirect(url_for("login"))

    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    flash("Aap successfully logout ho gaye.", "success")
    return redirect(url_for("index"))


# ---------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------
@app.route("/dashboard")
@login_required
def dashboard():
    conn = get_db()
    history = conn.execute(
        "SELECT * FROM predictions WHERE user_id=? ORDER BY id DESC LIMIT 10",
        (session["user_id"],),
    ).fetchall()
    conn.close()
    return render_template("dashboard.html", history=history)


# ---------------------------------------------------------------------
# MODULE 1: Soil Analysis
# ---------------------------------------------------------------------
@app.route("/module/soil", methods=["GET", "POST"])
@login_required
def soil_analysis():
    result = None
    if request.method == "POST":
        N = float(request.form["N"])
        P = float(request.form["P"])
        K = float(request.form["K"])
        ph = float(request.form["ph"])
        moisture = float(request.form["moisture"])
        temperature = float(request.form["temperature"])

        X = np.array([[N, P, K, ph, moisture, temperature]])
        pred = ML["soil_model"].predict(X)[0]
        proba = ML["soil_model"].predict_proba(X)[0]
        fertility = ML["soil_le"].inverse_transform([pred])[0]
        confidence = round(float(max(proba)) * 100, 1)

        tips = {
            "Low": "Organic compost aur nitrogen-rich fertilizer add karein. Soil ko till karke aeration improve karein.",
            "Medium": "Balanced NPK fertilizer use karein aur crop rotation follow karein.",
            "High": "Soil already fertile hai — halki maintenance dose kaafi hai, over-fertilization avoid karein.",
        }
        result = {"fertility": fertility, "confidence": confidence, "tip": tips[fertility]}
        log_prediction(session["user_id"], "Soil Analysis",
                        f"N={N}, P={P}, K={K}, pH={ph}, moisture={moisture}%, temp={temperature}°C",
                        f"{fertility} fertility ({confidence}%)")

    return render_template("soil.html", result=result)


# ---------------------------------------------------------------------
# MODULE 2: Crop Disease Detection (symptom-based)
# ---------------------------------------------------------------------
@app.route("/module/disease", methods=["GET", "POST"])
@login_required
def disease_detection():
    result = None
    if request.method == "POST":
        leaf_spots = float(request.form["leaf_spots"])
        yellowing = float(request.form["yellowing"])
        wilting = float(request.form["wilting"])
        white_powder = float(request.form["white_powder"])
        humidity = float(request.form["humidity"])

        X = np.array([[leaf_spots, yellowing, wilting, white_powder, humidity]])
        pred = ML["disease_model"].predict(X)[0]
        proba = ML["disease_model"].predict_proba(X)[0]

        # The hand-saved disease pickle already contains string class labels,
        # so we should use the direct prediction instead of re-inverting it.
        disease = pred if isinstance(pred, str) else ML["disease_le"].inverse_transform([pred])[0]
        confidence = round(float(max(proba)) * 100, 1)

        advice = {
            "Healthy": "Crop swasth hai! Regular monitoring jaari rakhein.",
            "Leaf Blight": "Affected leaves hata dein, copper-based fungicide spray karein, water logging avoid karein.",
            "Powdery Mildew": "Sulfur spray karein aur plants ke beech proper spacing rakhein for airflow.",
            "Bacterial Wilt": "Infected plants ko turant hata dein, crop rotation karein, streptocycline spray useful hai.",
            "Leaf Rust": "Resistant variety use karein, propiconazole-based fungicide spray karein.",
        }
        result = {"disease": disease, "confidence": confidence, "advice": advice[disease]}
        log_prediction(session["user_id"], "Disease Detection",
                        f"spots={leaf_spots}, yellowing={yellowing}, wilting={wilting}, powder={white_powder}, humidity={humidity}%",
                        f"{disease} ({confidence}%)")

    return render_template("disease.html", result=result)


# ---------------------------------------------------------------------
# MODULE 3: Pesticide Recommendation
# ---------------------------------------------------------------------
@app.route("/module/pesticide", methods=["GET", "POST"])
@login_required
def pesticide_recommendation():
    result = None
    diseases = ["Healthy", "Leaf Blight", "Powdery Mildew", "Bacterial Wilt", "Leaf Rust"]
    if request.method == "POST":
        crop = request.form["crop"]
        disease = request.form["disease"]
        severity = float(request.form["severity"])
        humidity = float(request.form["humidity"])

        enc = ML["pesticide_enc"]
        crop_code = enc["crop_encoder"].transform([crop])[0]
        disease_code = enc["disease_encoder"].transform([disease])[0]

        X = np.array([[crop_code, disease_code, severity, humidity]])
        pred = ML["pesticide_model"].predict(X)[0]
        pesticide = enc["pesticide_encoder"].inverse_transform([pred])[0]

        result = {"pesticide": pesticide, "crop": crop, "disease": disease}
        log_prediction(session["user_id"], "Pesticide Recommendation",
                        f"crop={crop}, disease={disease}, severity={severity}, humidity={humidity}%",
                        pesticide)

    return render_template("pesticide.html", result=result, crops=CROPS, diseases=diseases)


# ---------------------------------------------------------------------
# MODULE 4: Fertilizer Recommendation
# ---------------------------------------------------------------------
@app.route("/module/fertilizer", methods=["GET", "POST"])
@login_required
def fertilizer_recommendation():
    result = None
    if request.method == "POST":
        crop = request.form["crop"]
        soil = request.form["soil"]
        N = float(request.form["N"])
        P = float(request.form["P"])
        K = float(request.form["K"])

        enc = ML["fertilizer_enc"]
        crop_code = enc["crop_encoder"].transform([crop])[0]
        soil_code = enc["soil_encoder"].transform([soil])[0]

        X = np.array([[crop_code, soil_code, N, P, K]])
        pred = ML["fertilizer_model"].predict(X)[0]
        fertilizer = enc["fertilizer_encoder"].inverse_transform([pred])[0]

        result = {"fertilizer": fertilizer, "crop": crop, "soil": soil}
        log_prediction(session["user_id"], "Fertilizer Recommendation",
                        f"crop={crop}, soil={soil}, N={N}, P={P}, K={K}",
                        fertilizer)

    return render_template("fertilizer.html", result=result, crops=CROPS, soil_types=SOIL_TYPES)


# ---------------------------------------------------------------------
# MODULE 5: Yield Prediction
# ---------------------------------------------------------------------
@app.route("/module/yield", methods=["GET", "POST"])
@login_required
def yield_prediction():
    result = None
    if request.method == "POST":
        crop = request.form["crop"]
        area = float(request.form["area"])
        rainfall = float(request.form["rainfall"])
        temperature = float(request.form["temperature"])
        fertilizer_used = float(request.form["fertilizer_used"])
        soil_quality = float(request.form["soil_quality"])

        enc = ML["yield_enc"]
        crop_code = enc["crop_encoder"].transform([crop])[0]

        X = np.array([[crop_code, area, rainfall, temperature, fertilizer_used, soil_quality]])
        pred = ML["yield_model"].predict(X)[0]
        total_yield = round(float(pred) * area, 2)

        result = {"yield_per_ha": round(float(pred), 2), "total_yield": total_yield,
                  "area": area, "crop": crop}
        log_prediction(session["user_id"], "Yield Prediction",
                        f"crop={crop}, area={area}ha, rainfall={rainfall}mm, temp={temperature}°C",
                        f"{round(float(pred),2)} t/ha (total {total_yield} t)")

    return render_template("yield_page.html", result=result, crops=CROPS)


# ---------------------------------------------------------------------
# Farmer Friend Chatbot (rule-based)
# ---------------------------------------------------------------------
CHATBOT_RULES = [
    (["hi", "hello", "hey", "namaste"], "Namaste! Main Farmer Friend hu 🌾. Aap mujhse crop disease, soil, pesticide, fertilizer ya yield ke baare me pooch sakte hain."),
    (["disease", "bimari", "rog"], "Crop me disease detect karne ke liye 'Disease Detection' module use karein — leaf symptoms daaliye aur AI turant diagnosis dega."),
    (["soil", "mitti"], "Soil ki health check karne ke liye 'Soil Analysis' module use karein — N, P, K, pH values daalein."),
    (["pesticide", "keet", "kirtnashak"], "'Pesticide Recommendation' module me apni crop aur disease select karein, hum best pesticide suggest karenge."),
    (["fertilizer", "khaad"], "'Fertilizer Recommendation' module me apni soil aur crop details daalein, hum sahi fertilizer batayenge."),
    (["yield", "upaj", "paidawar"], "'Yield Prediction' module me area, rainfall, temperature daalein — hum expected yield predict karenge."),
    (["weather", "mausam"], "Abhi weather module development me hai, jaldi add hoga. Tab tak local IMD forecast follow karein."),
    (["thanks", "thank you", "shukriya", "dhanyawad"], "Aapka swagat hai! Kheti me shubhkamnayein 🌱"),
    (["bye", "goodbye", "alvida"], "Alvida! Kheti me shubhkamnayein, dobara zaroor aaiyega. 🌾"),
]
DEFAULT_REPLY = "Maaf kijiye, main abhi sirf soil, disease, pesticide, fertilizer aur yield se related sawalon me madad kar sakta hu. Kripya upar diye gaye modules explore karein!"


@app.route("/api/chatbot", methods=["POST"])
def chatbot_reply():
    msg = request.json.get("message", "").lower().strip()
    for keywords, reply in CHATBOT_RULES:
        if any(k in msg for k in keywords):
            return jsonify({"reply": reply})
    return jsonify({"reply": DEFAULT_REPLY})


if __name__ == "__main__":
    init_db()
    if not MODELS_LOADED:
        print("WARNING: Models not found. Run 'python3 train_models.py' first.")
    app.run(debug=True, port=5000)
