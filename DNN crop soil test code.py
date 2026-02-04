import numpy as np
import tensorflow as tf
import pickle
import random

# =========================================
# Load Model & Encoders
# =========================================
model = tf.keras.models.load_model("crop_growth_model.keras")
le_crop = pickle.load(open("crop_encoder.pkl", "rb"))
le_soil = pickle.load(open("soil_encoder.pkl", "rb"))
scaler  = pickle.load(open("scaler.pkl", "rb"))

# =========================================
# Soil Profiles (Same as Training)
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
# Crop–Soil Compatibility Matrix
# (0 = not suitable, 1 = ideal)
# =========================================
crop_soil_matrix = {
    "Rice":    {"Alluvial":1.0,"Clayey":0.9,"Loamy":0.8},
    "Wheat":   {"Loamy":1.0,"Alluvial":0.9,"Black":0.8},
    "Barley":  {"Loamy":1.0,"Black":0.8,"Clayey":0.6,"Red":0.5,"Sandy":0.4},
    "Maize":   {"Loamy":1.0,"Alluvial":0.9,"Black":0.8},
    "Cotton":  {"Black":1.0,"Loamy":0.9,"Alluvial":0.8},
    "Potato":  {"Loamy":1.0,"Alluvial":0.9}
}

# =========================================
# Max Growth Ceiling per Crop (DISPLAY ONLY)
# =========================================
max_growth_for_crop = {
    "Rice": 90,
    "Wheat": 85,
    "Barley": 65,
    "Maize": 80,
    "Cotton": 88,
    "Potato": 82
}

# =========================================
# Fertilizer Recommendation
# =========================================
def fertilizer_rule(n, p, k):
    if n < 40:
        return "Urea"
    elif p < 40:
        return "DAP"
    elif k < 40:
        return "MOP"
    else:
        return "Organic Compost"

# =========================================
# User Input
# =========================================
print(f"\nAvailable crops: {', '.join(le_crop.classes_)}")
crop_name = input("Enter Crop Name: ").strip()

if crop_name not in le_crop.classes_:
    raise ValueError("❌ Invalid crop name")

crop_enc = le_crop.transform([crop_name])[0]

# =========================================
# Prediction
# =========================================
print(f"\n🌱 SUITABLE SOIL ADVISORY FOR {crop_name.upper()} 🌱")
print("===================================================")

results = []

for soil_name in le_soil.classes_:

    if soil_name not in soil_profiles:
        continue

    # ---------- SAFE COMPATIBILITY LOGIC ----------
    if crop_name in crop_soil_matrix:
        compatibility_weight = crop_soil_matrix[crop_name].get(soil_name, 0)
        if compatibility_weight <= 0:
            continue
    else:
        # No expert rules → ML decides
        compatibility_weight = 1.0

    # Climate (realistic range)
    temperature = round(random.uniform(25, 35), 1)
    humidity    = round(random.uniform(55, 80), 1)

    profile = soil_profiles[soil_name]
    moisture = profile["moisture"]
    n, p, k  = profile["n"], profile["p"], profile["k"]

    soil_enc = le_soil.transform([soil_name])[0]

    num_data = np.array([[temperature, humidity, moisture, n, p, k]])
    num_scaled = scaler.transform(num_data)

    # ---------- ML Prediction ----------
    base_growth = model.predict(
        {
            "crop_input": np.array([crop_enc]),
            "soil_input": np.array([soil_enc]),
            "num_input": num_scaled
        },
        verbose=0
    )[0][0]

    # ---------- Rule-adjusted growth (decision value) ----------
    adjusted_growth = base_growth * compatibility_weight

    # ---------- DISPLAY NORMALIZATION ----------
    max_g = max_growth_for_crop.get(crop_name, 85)
    growth_display = (adjusted_growth / max_g) * 100
    growth_display = round(max(0, min(growth_display, 100)), 2)

    results.append({
        "soil": soil_name,
        "temperature": temperature,
        "moisture": moisture,
        "n": n,
        "p": p,
        "k": k,
        "growth": growth_display,
        "fertilizer": fertilizer_rule(n, p, k)
    })

# =========================================
# Output
# =========================================
results.sort(key=lambda x: x["growth"], reverse=True)

if not results:
    print("⚠️ No suitable soils found for this crop.")
else:
    print(f"\n{'Soil':<12} | {'Temp °C':<8} | {'Moisture %':<10} | {'N':<4} | {'P':<4} | {'K':<4} | {'Growth %':<9} | {'Fertilizer'}")
    print("-" * 95)

    for r in results:
        print(
            f"{r['soil']:<12} | {r['temperature']:<8.1f} | {r['moisture']:<10.1f} | "
            f"{r['n']:<4} | {r['p']:<4} | {r['k']:<4} | {r['growth']:<9.2f} | {r['fertilizer']}"
        )

    best = results[0]
    print("\n✅ BEST SOIL RECOMMENDATION")
    print("---------------------------")
    print(f"Soil Type   : {best['soil']}")
    print(f"Growth %    : {best['growth']} (normalized)")
    print(f"Temperature : {best['temperature']} °C")
    print(f"Moisture    : {best['moisture']} %")
    print(f"NPK         : {best['n']} / {best['p']} / {best['k']}")
    print(f"Fertilizer  : {best['fertilizer']}")
