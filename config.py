"""
CropVision AI - central configuration
--------------------------------------
Every list/order below was reverse-engineered from the .pkl files you
uploaded (feature_names_in_, classes_) and from your training notebooks.

A few things could NOT be recovered from the .pkl files because scikit-learn
does not save them, and they are marked "PLEASE VERIFY" below. The app will
run fine with the current placeholders, but double check them against your
original CSVs (fertilizer_data.csv / yield_data.csv) before you trust the
results in front of anyone else.
"""

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")

SECRET_KEY = os.environ.get("SECRET_KEY", "dev-secret-change-me-in-production")
SQLALCHEMY_DATABASE_URI = os.environ.get(
    "DATABASE_URL", "sqlite:///" + os.path.join(BASE_DIR, "cropvision.db")
)

# ---------------------------------------------------------------------------
# 1. Crop Disease Detection  (crop_disease_model.pkl - RandomForestClassifier)
# ---------------------------------------------------------------------------
DISEASE_MODEL_PATH = os.path.join(MODELS_DIR, "crop_disease_model.pkl")
DISEASE_FEATURES = ["leaf_spots", "yellowing", "wilting", "white_powder", "humidity"]
# leaf_spots / yellowing / wilting / white_powder are treated as Yes(1) / No(0)
# humidity is a plain 0-100 percentage number.
DISEASE_CLASSES = [
    "Bacterial Wilt", "Healthy", "Leaf Blight", "Leaf Rust", "Powdery Mildew",
]

# ---------------------------------------------------------------------------
# 2. Soil Analysis (soil_fertility_model.pkl - DecisionTreeClassifier)
# ---------------------------------------------------------------------------
SOIL_MODEL_PATH = os.path.join(MODELS_DIR, "soil_fertility_model.pkl")
SOIL_FEATURES = ["N", "P", "K", "ph", "moisture", "temperature"]
# PLEASE VERIFY: classes_ in the pkl are the raw ints [0, 1, 2]. There was no
# notebook for this model in your zip, so this Low/Medium/High order is the
# standard convention for this kind of dataset, not something read from the
# file. Swap the order below if your own labelling was different.
SOIL_FERTILITY_LABELS = {0: "Low Fertility", 1: "Medium Fertility", 2: "High Fertility"}

# ---------------------------------------------------------------------------
# 3. Pesticide Recommendation (pesticide.pkl - DecisionTreeClassifier)
# ---------------------------------------------------------------------------
PESTICIDE_MODEL_PATH = os.path.join(MODELS_DIR, "pesticide.pkl")
PESTICIDE_BASE_FEATURES = ["severity", "humidity"]
PESTICIDE_CROPS = [
    "Cotton", "Maize", "Potato", "Rice", "Soybean", "Sugarcane", "Tomato", "Wheat",
]
PESTICIDE_DISEASES = DISEASE_CLASSES  # same 5 disease labels, reused as one-hot input
# severity is a 1-10 number, humidity is a 0-100 percentage.

# ---------------------------------------------------------------------------
# 4. Fertilizer Recommendation (fertilizer.pkl - multi-output RandomForestClassifier)
# ---------------------------------------------------------------------------
FERTILIZER_MODEL_PATH = os.path.join(MODELS_DIR, "fertilizer.pkl")
FERTILIZER_BASE_FEATURES = ["N", "P", "K"]
FERTILIZER_CROPS = [
    "Cotton", "Maize", "Potato", "Rice", "Soybean", "Sugarcane", "Tomato", "Wheat",
]
FERTILIZER_SOILS = ["Black", "Clayey", "Loamy", "Red", "Sandy"]
# PLEASE VERIFY: your notebook trained on `y = pd.get_dummies(df["fertilizer"])`,
# and scikit-learn does not persist those 5 column names inside the .pkl, so
# they could not be recovered automatically. Replace these 5 placeholders
# with your real fertilizer names in the SAME alphabetical order pandas would
# have produced from fertilizer_data.csv, or the recommendation shown will be
# labelled wrong even though the underlying prediction is correct.
FERTILIZER_LABELS = [
    "Fertilizer Option 1",
    "Fertilizer Option 2",
    "Fertilizer Option 3",
    "Fertilizer Option 4",
    "Fertilizer Option 5",
]

# ---------------------------------------------------------------------------
# 5. Yield Prediction (yield.pkl - RandomForestRegressor)
# ---------------------------------------------------------------------------
YIELD_MODEL_PATH = os.path.join(MODELS_DIR, "yield.pkl")
YIELD_FEATURES = ["crop", "area", "rainfall", "temperature", "fertilizer_used", "soil_quality"]
# PLEASE VERIFY: your notebook ran `LabelEncoder().fit_transform(X["crop"])`.
# LabelEncoder assigns integer codes in sorted alphabetical order of the
# strings it sees, so this list (also alphabetical) should reproduce the same
# codes IF this is the same 8-crop list used in yield_data.csv. If your yield
# dataset used a different/larger set of crop names, update this list to
# match that CSV's alphabetical order exactly.
YIELD_CROPS = [
    "Cotton", "Maize", "Potato", "Rice", "Soybean", "Sugarcane", "Tomato", "Wheat",
]
# area: hectares, rainfall: mm, temperature: °C,
# fertilizer_used: Yes/No (encoded 1/0), soil_quality: 1-10 score.
