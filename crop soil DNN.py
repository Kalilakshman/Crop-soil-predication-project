import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import pickle

# =========================================
# Load Dataset
# =========================================
df = pd.read_csv("data_core.csv")
df.columns = df.columns.str.strip()

# =========================================
# Realistic Soil Profiles (Baseline)
# =========================================
soil_profiles = {
    "Black":    {"moisture": 55, "n": 75, "p": 45, "k": 70},
    "Red":      {"moisture": 38, "n": 35, "p": 30, "k": 40},
    "Alluvial": {"moisture": 50, "n": 65, "p": 55, "k": 55},
    "Laterite": {"moisture": 42, "n": 25, "p": 20, "k": 30},
    "Sandy":    {"moisture": 22, "n": 20, "p": 18, "k": 22},
    "Clayey":   {"moisture": 60, "n": 60, "p": 48, "k": 50},
    "Loamy":    {"moisture": 48, "n": 70, "p": 60, "k": 60}
}

# =========================================
# Enforce Soil Logic into Dataset
# =========================================
def apply_soil_profile(row):
    soil = row["Soil Type"]
    profile = soil_profiles.get(soil)

    if profile:
        row["Moisture"]     = profile["moisture"]     + np.random.normal(0, 3)
        row["Nitrogen"]     = profile["n"]            + np.random.normal(0, 4)
        row["Phosphorous"]  = profile["p"]            + np.random.normal(0, 3)
        row["Potassium"]    = profile["k"]            + np.random.normal(0, 3)
    return row

df = df.apply(apply_soil_profile, axis=1)

# Clip values to realistic bounds
for col in ["Moisture","Nitrogen","Phosphorous","Potassium"]:
    df[col] = df[col].clip(0, 100)

# =========================================
# Encode Categorical Columns
# =========================================
le_crop = LabelEncoder()
le_soil = LabelEncoder()

df["Crop_enc"] = le_crop.fit_transform(df["Crop Type"])
df["Soil_enc"] = le_soil.fit_transform(df["Soil Type"])

# =========================================
# Numerical Features
# =========================================
num_features = [
    "Temparature",
    "Humidity",
    "Moisture",
    "Nitrogen",
    "Phosphorous",
    "Potassium"
]

X_num = df[num_features].values

# =========================================
# Realistic Growth Formula (Target)
# =========================================
temp = df["Temparature"].values
hum  = df["Humidity"].values
moist= df["Moisture"].values
n    = df["Nitrogen"].values
p    = df["Phosphorous"].values
k    = df["Potassium"].values

growth = (
    0.30 * moist +
    0.20 * n +
    0.15 * p +
    0.15 * k +
    0.10 * hum +
    0.10 * (100 - np.abs(temp - 30))
)

growth = np.clip(growth, 40, 95)

# =========================================
# Inputs
# =========================================
X_crop = df["Crop_enc"].values
X_soil = df["Soil_enc"].values
y = growth

# =========================================
# Scale Numerical Data
# =========================================
scaler = StandardScaler()
X_num = scaler.fit_transform(X_num)

# =========================================
# Train-Test Split
# =========================================
Xnum_tr, Xnum_te, Xcrop_tr, Xcrop_te, Xsoil_tr, Xsoil_te, y_tr, y_te = train_test_split(
    X_num, X_crop, X_soil, y, test_size=0.2, random_state=42
)

# =========================================
# Model Inputs
# =========================================
input_crop = tf.keras.Input(shape=(1,), name="crop_input")
input_soil = tf.keras.Input(shape=(1,), name="soil_input")
input_num  = tf.keras.Input(shape=(6,), name="num_input")

# =========================================
# Embeddings
# =========================================
crop_embed = tf.keras.layers.Embedding(len(le_crop.classes_), 6)(input_crop)
soil_embed = tf.keras.layers.Embedding(len(le_soil.classes_), 5)(input_soil)

crop_flat = tf.keras.layers.Flatten()(crop_embed)
soil_flat = tf.keras.layers.Flatten()(soil_embed)

# =========================================
# Merge
# =========================================
merged = tf.keras.layers.Concatenate()([crop_flat, soil_flat, input_num])

# =========================================
# DNN
# =========================================
x = tf.keras.layers.Dense(128, activation="relu")(merged)
x = tf.keras.layers.Dense(64, activation="relu")(x)
x = tf.keras.layers.Dense(32, activation="relu")(x)

output = tf.keras.layers.Dense(1, activation="linear")(x)

model = tf.keras.Model(
    inputs=[input_crop, input_soil, input_num],
    outputs=output
)

model.compile(
    optimizer="adam",
    loss="mse",
    metrics=["mae"]
)

model.summary()

# =========================================
# Train
# =========================================
model.fit(
    {"crop_input": Xcrop_tr, "soil_input": Xsoil_tr, "num_input": Xnum_tr},
    y_tr,
    epochs=40,
    batch_size=32,
    validation_split=0.1
)

# =========================================
# Save Artifacts
# =========================================
model.save("crop_growth_model.keras")
pickle.dump(le_crop, open("crop_encoder.pkl", "wb"))
pickle.dump(le_soil, open("soil_encoder.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))

print("✅ Real-world soil-aware growth model trained successfully")
