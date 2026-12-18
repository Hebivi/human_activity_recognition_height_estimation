import glob

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

activities = ["walking", "running", "stairs_up", "stairs_down", "jumping_jacks", "squats"]

# Personen laden
people = pd.read_csv("data/metadata/participants.csv", encoding="utf-8-sig")
people = people.dropna(subset=["height_cm"])

walking_files = glob.glob("data/activity/walking/*.csv")
ids = [f.split("_")[1] for f in walking_files]
people = people[people["participant_id"].isin(ids)]

results = []

for activity in activities:
    step_freqs = []
    swings = []

    for person in people["participant_id"]:
        freqs = []
        amps = []

        for file in glob.glob(f"data/activity/{activity}/*_{person}_*.csv"):
            df = pd.read_csv(file)
            x = df["right_thigh_gyro_x_dps"]
            y = df["right_thigh_gyro_y_dps"]
            z = df["right_thigh_gyro_z_dps"]

            # Merkmal 1: Schrittfrequenz
            # x-Achse, weil dort das Bein vor und zurück schwingt
            strength = np.abs(np.fft.rfft(x - x.mean()))
            freq = np.fft.rfftfreq(len(x), d=1 / 50)
            ok = (freq > 0.3) & (freq < 3)
            freqs.append(freq[ok][strength[ok].argmax()])

            # Merkmal 2: Schwung = Höhe der Ausschläge (alle drei Achsen)
            signal = np.sqrt(x**2 + y**2 + z**2)
            amps.append(np.percentile(signal, 95))

        step_freqs.append(np.mean(freqs))
        swings.append(np.mean(amps))

    data = people.copy()
    data["step_freq"] = step_freqs
    data["swing"] = swings

    # Größe schätzen (Leave-One-Subject-Out)
    features = ["step_freq", "swing"]
    errors = []

    for i, person in data.iterrows():
        others = data.drop(i)
        model = LinearRegression()
        model.fit(others[features], others["height_cm"])
        guess = model.predict(data.loc[[i], features])[0]
        errors.append(abs(person["height_cm"] - guess))

    results.append({
        "Aktivität": activity,
        "Korr. Frequenz": round(data["height_cm"].corr(data["step_freq"]), 2),
        "Korr. Schwung": round(data["height_cm"].corr(data["swing"]), 2),
        "Fehler (cm)": round(np.mean(errors), 1),
    })

results = pd.DataFrame(results)
print(results.to_string(index=False))
print()
print("Zum Vergleich: Baseline Durchschnitt 7.5 cm, Baseline Geschlecht 5.7 cm")

# Balkendiagramm: Fehler pro Aktivität mit den Baselines als Linien
plt.bar(results["Aktivität"], results["Fehler (cm)"])
plt.axhline(7.5, color="gray", linestyle="--", label="Baseline Durchschnitt (7.5 cm)")
plt.axhline(5.7, color="red", linestyle="--", label="Baseline Geschlecht (5.7 cm)")
plt.ylabel("Fehler (cm)")
plt.title("Wie gut schätzt jede Aktivität die Größe? (kleiner = besser)")
plt.xticks(rotation=30)
plt.legend()
plt.tight_layout()
plt.show()
