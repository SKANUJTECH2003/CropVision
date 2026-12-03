"""
CropVision AI - Model Training Script
--------------------------------------
Generates realistic synthetic agricultural datasets and trains real
scikit-learn models (RandomForest) for each module. Models + encoders
are saved to /models as .pkl files, loaded by app.py at runtime.

Run: python3 train_models.py
"""
import numpy as np
import pandas as pd
import joblib
import os
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, r2_score, mean_absolute_error

np.random.seed(42)
MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

CROPS = ["Wheat", "Rice", "Maize", "Cotton", "Sugarcane", "Potato", "Tomato", "Soybean"]
SOIL_TYPES = ["Sandy", "Loamy", "Clayey", "Black", "Red"]


def save(obj, name):
    joblib.dump(obj, os.path.join(MODELS_DIR, name))
    print(f"  saved -> models/{name}")


# ---------------------------------------------------------------------
# 1. SOIL ANALYSIS  -> predicts soil fertility category
# ---------------------------------------------------------------------
def train_soil_model(n=3000):
    print("\n[1/5] Soil Analysis model")
    N = np.random.uniform(0, 140, n)
    P = np.random.uniform(5, 145, n)
    K = np.random.uniform(5, 205, n)
    ph = np.random.uniform(3.5, 9.5, n)
    moisture = np.random.uniform(5, 95, n)
    temperature = np.random.uniform(10, 45, n)

    score = (
        (N / 140) * 25 + (P / 145) * 20 + (K / 205) * 20
        + (1 - abs(ph - 6.5) / 3) * 20
        + (moisture / 95) * 15
        + np.random.normal(0, 5, n)
    )
    fertility = pd.cut(score, bins=[-999, 35, 65, 999], labels=["Low", "Medium", "High"])

    df = pd.DataFrame({"N": N, "P": P, "K": K, "ph": ph, "moisture": moisture,
                        "temperature": temperature, "fertility": fertility})
    df.to_csv(os.path.join(DATA_DIR, "soil_data.csv"), index=False)

    le = LabelEncoder()
    y = le.fit_transform(df["fertility"])
    X = df[["N", "P", "K", "ph", "moisture", "temperature"]]

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42)
    model.fit(Xtr, ytr)
    acc = accuracy_score(yte, model.predict(Xte))
    print(f"  accuracy: {acc:.3f}")

    save(model, "soil_model.pkl")
    save(le, "soil_label_encoder.pkl")


# ---------------------------------------------------------------------
# 2. CROP DISEASE DETECTION -> predicts disease from symptom scores
# ---------------------------------------------------------------------
def train_disease_model(n=4000):
    print("\n[2/5] Crop Disease Detection model")
    diseases = ["Healthy", "Leaf Blight", "Powdery Mildew", "Bacterial Wilt", "Leaf Rust"]
    rows = []
    for _ in range(n):
        d = np.random.choice(diseases)
        if d == "Healthy":
            leaf_spots = np.random.uniform(0, 2)
            yellowing = np.random.uniform(0, 2)
            wilting = np.random.uniform(0, 2)
            white_powder = np.random.uniform(0, 1)
            humidity = np.random.uniform(30, 70)
        elif d == "Leaf Blight":
            leaf_spots = np.random.uniform(6, 10)
            yellowing = np.random.uniform(4, 8)
            wilting = np.random.uniform(2, 6)
            white_powder = np.random.uniform(0, 2)
            humidity = np.random.uniform(60, 95)
        elif d == "Powdery Mildew":
            leaf_spots = np.random.uniform(1, 4)
            yellowing = np.random.uniform(2, 5)
            wilting = np.random.uniform(0, 3)
            white_powder = np.random.uniform(6, 10)
            humidity = np.random.uniform(40, 70)
        elif d == "Bacterial Wilt":
            leaf_spots = np.random.uniform(1, 3)
            yellowing = np.random.uniform(3, 7)
            wilting = np.random.uniform(7, 10)
            white_powder = np.random.uniform(0, 1)
            humidity = np.random.uniform(55, 90)
        else:  # Leaf Rust
            leaf_spots = np.random.uniform(5, 9)
            yellowing = np.random.uniform(5, 9)
            wilting = np.random.uniform(1, 4)
            white_powder = np.random.uniform(0, 2)
            humidity = np.random.uniform(50, 85)
        rows.append([leaf_spots, yellowing, wilting, white_powder, humidity, d])

    df = pd.DataFrame(rows, columns=["leaf_spots", "yellowing", "wilting", "white_powder", "humidity", "disease"])
    df.to_csv(os.path.join(DATA_DIR, "disease_data.csv"), index=False)

    le = LabelEncoder()
    y = le.fit_transform(df["disease"])
    X = df[["leaf_spots", "yellowing", "wilting", "white_powder", "humidity"]]

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestClassifier(n_estimators=250, max_depth=12, random_state=42)
    model.fit(Xtr, ytr)
    acc = accuracy_score(yte, model.predict(Xte))
    print(f"  accuracy: {acc:.3f}")

    save(model, "disease_model.pkl")
    save(le, "disease_label_encoder.pkl")


# ---------------------------------------------------------------------
# 3. PESTICIDE RECOMMENDATION -> recommend pesticide from crop+disease+severity
# ---------------------------------------------------------------------
def train_pesticide_model(n=4000):
    print("\n[3/5] Pesticide Recommendation model")
    diseases = ["Healthy", "Leaf Blight", "Powdery Mildew", "Bacterial Wilt", "Leaf Rust"]
    pesticide_map = {
        "Leaf Blight": ["Mancozeb 75% WP", "Copper Oxychloride"],
        "Powdery Mildew": ["Sulfur Dust 80%", "Hexaconazole 5% EC"],
        "Bacterial Wilt": ["Streptocycline Spray", "Copper Oxychloride"],
        "Leaf Rust": ["Propiconazole 25% EC", "Mancozeb 75% WP"],
        "Healthy": ["No Treatment Needed", "Neem Oil (Preventive)"],
    }
    crop_le = LabelEncoder().fit(CROPS)
    dis_le = LabelEncoder().fit(diseases)

    rows = []
    for _ in range(n):
        crop = np.random.choice(CROPS)
        disease = np.random.choice(diseases)
        severity = np.random.uniform(0, 10) if disease != "Healthy" else np.random.uniform(0, 2)
        humidity = np.random.uniform(30, 95)
        options = pesticide_map[disease]
        # severity decides which of the two options is recommended -> learnable pattern
        pesticide = options[0] if severity >= 5 else options[-1]
        rows.append([crop, disease, severity, humidity, pesticide])

    df = pd.DataFrame(rows, columns=["crop", "disease", "severity", "humidity", "pesticide"])
    df.to_csv(os.path.join(DATA_DIR, "pesticide_data.csv"), index=False)

    pest_le = LabelEncoder()
    y = pest_le.fit_transform(df["pesticide"])
    X = pd.DataFrame({
        "crop": crop_le.transform(df["crop"]),
        "disease": dis_le.transform(df["disease"]),
        "severity": df["severity"],
        "humidity": df["humidity"],
    })

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42)
    model.fit(Xtr, ytr)
    acc = accuracy_score(yte, model.predict(Xte))
    print(f"  accuracy: {acc:.3f}")

    save(model, "pesticide_model.pkl")
    save({"crop_encoder": crop_le, "disease_encoder": dis_le, "pesticide_encoder": pest_le,
          "diseases": diseases}, "pesticide_encoders.pkl")


# ---------------------------------------------------------------------
# 4. FERTILIZER RECOMMENDATION -> recommend fertilizer from crop + NPK + soil type
# ---------------------------------------------------------------------
def train_fertilizer_model(n=4000):
    print("\n[4/5] Fertilizer Recommendation model")
    fertilizers = ["Urea", "DAP (Di-Ammonium Phosphate)", "MOP (Muriate of Potash)",
                   "NPK 20-20-20", "Vermicompost / Organic Manure"]
    crop_le = LabelEncoder().fit(CROPS)
    soil_le = LabelEncoder().fit(SOIL_TYPES)

    rows = []
    for _ in range(n):
        crop = np.random.choice(CROPS)
        soil = np.random.choice(SOIL_TYPES)
        N = np.random.uniform(0, 140)
        P = np.random.uniform(5, 145)
        K = np.random.uniform(5, 205)

        if N < 40:
            fert = "Urea"
        elif P < 40:
            fert = "DAP (Di-Ammonium Phosphate)"
        elif K < 60:
            fert = "MOP (Muriate of Potash)"
        elif N > 100 and P > 100 and K > 100:
            fert = "Vermicompost / Organic Manure"
        else:
            fert = "NPK 20-20-20"
        rows.append([crop, soil, N, P, K, fert])

    df = pd.DataFrame(rows, columns=["crop", "soil", "N", "P", "K", "fertilizer"])
    df.to_csv(os.path.join(DATA_DIR, "fertilizer_data.csv"), index=False)

    fert_le = LabelEncoder()
    y = fert_le.fit_transform(df["fertilizer"])
    X = pd.DataFrame({
        "crop": crop_le.transform(df["crop"]),
        "soil": soil_le.transform(df["soil"]),
        "N": df["N"], "P": df["P"], "K": df["K"],
    })

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42)
    model.fit(Xtr, ytr)
    acc = accuracy_score(yte, model.predict(Xte))
    print(f"  accuracy: {acc:.3f}")

    save(model, "fertilizer_model.pkl")
    save({"crop_encoder": crop_le, "soil_encoder": soil_le, "fertilizer_encoder": fert_le},
         "fertilizer_encoders.pkl")


# ---------------------------------------------------------------------
# 5. YIELD PREDICTION -> regression: tons per hectare
# ---------------------------------------------------------------------
def train_yield_model(n=4000):
    print("\n[5/5] Yield Prediction model")
    crop_le = LabelEncoder().fit(CROPS)
    rows = []
    for _ in range(n):
        crop = np.random.choice(CROPS)
        area = np.random.uniform(0.5, 20)
        rainfall = np.random.uniform(200, 2000)
        temperature = np.random.uniform(10, 42)
        fertilizer_used = np.random.uniform(20, 300)
        soil_quality = np.random.uniform(0, 100)

        base = 2.5 + (soil_quality / 100) * 3 + (fertilizer_used / 300) * 2.5
        rain_factor = 1 - abs(rainfall - 1000) / 2000
        temp_factor = 1 - abs(temperature - 25) / 40
        yield_val = base * max(rain_factor, 0.3) * max(temp_factor, 0.3)
        yield_val += np.random.normal(0, 0.3)
        yield_val = max(yield_val, 0.2)
        rows.append([crop, area, rainfall, temperature, fertilizer_used, soil_quality, yield_val])

    df = pd.DataFrame(rows, columns=["crop", "area", "rainfall", "temperature",
                                      "fertilizer_used", "soil_quality", "yield_tph"])
    df.to_csv(os.path.join(DATA_DIR, "yield_data.csv"), index=False)

    X = pd.DataFrame({
        "crop": crop_le.transform(df["crop"]),
        "area": df["area"], "rainfall": df["rainfall"], "temperature": df["temperature"],
        "fertilizer_used": df["fertilizer_used"], "soil_quality": df["soil_quality"],
    })
    y = df["yield_tph"]

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestRegressor(n_estimators=250, max_depth=12, random_state=42)
    model.fit(Xtr, ytr)
    r2 = r2_score(yte, model.predict(Xte))
    mae = mean_absolute_error(yte, model.predict(Xte))
    print(f"  R2: {r2:.3f}  MAE: {mae:.3f} t/ha")

    save(model, "yield_model.pkl")
    save({"crop_encoder": crop_le}, "yield_encoders.pkl")


if __name__ == "__main__":
    print("=" * 60)
    print("CropVision AI - Training all models on synthetic datasets")
    print("=" * 60)
    train_soil_model()
    train_disease_model()
    train_pesticide_model()
    train_fertilizer_model()
    train_yield_model()
    print("\nAll models trained and saved to /models")
