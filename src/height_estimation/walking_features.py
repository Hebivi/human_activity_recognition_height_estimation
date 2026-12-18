import glob

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

# Personen laden
people = pd.read_csv("data/metadata/participants.csv", encoding="utf-8-sig")
people = people.dropna(subset=["height_cm"])

walking_files = glob.glob("data/activity/walking/*.csv")
ids = [f.split("_")[1] for f in walking_files]
people = people[people["participant_id"].isin(ids)]

# Zwei Merkmale für jede Person berechnen
step_freqs = []
swings = []

for person in people["participant_id"]:
    freqs = []
    amps = []

    for file in glob.glob(f"data/activity/walking/*_{person}_*.csv"):
        df = pd.read_csv(file)

        # Drei Achsen zu einer Gesamtstärke zusammenrechnen
        x = df["right_thigh_gyro_x_dps"]
        y = df["right_thigh_gyro_y_dps"]
        z = df["right_thigh_gyro_z_dps"]
        signal = np.sqrt(x**2 + y**2 + z**2)

        # Merkmal 1: Schrittfrequenz (wie in step_frequency.py)
        strength = np.abs(np.fft.rfft(signal - signal.mean()))
        freq = np.fft.rfftfreq(len(signal), d=1 / 50)
        ok = (freq > 0.5) & (freq < 1.5)
        freqs.append(freq[ok][strength[ok].argmax()])

        # Merkmal 2: Schwung = Höhe der Ausschläge
        # 95%-Wert statt Maximum, damit einzelne Ausreißer nicht stören
        amps.append(np.percentile(signal, 95))

    step_freqs.append(np.mean(freqs))
    swings.append(np.mean(amps))

people["step_freq"] = step_freqs
people["swing"] = swings
print(people[["participant_id", "gender", "height_cm", "step_freq", "swing"]])

# Korrelation von Schwung mit Größe
print()
print("Korrelation Schwung gesamt:", round(people["height_cm"].corr(people["swing"]), 2))
for gender, group in people.groupby("gender"):
    print(f"Korrelation Schwung {gender}:", round(group["height_cm"].corr(group["swing"]), 2))

# Größe aus beiden Merkmalen schätzen (Leave-One-Subject-Out)
features = ["step_freq", "swing"]
errors = []

for i, person in people.iterrows():
    others = people.drop(i)

    model = LinearRegression()
    model.fit(others[features], others["height_cm"])
    guess = model.predict(people.loc[[i], features])[0]

    errors.append(abs(person["height_cm"] - guess))

print()
print(f"Modell (Frequenz + Schwung): {np.mean(errors):.1f} cm Fehler")
print("Zum Vergleich: Baseline Durchschnitt 7.5 cm, Baseline Geschlecht 5.7 cm")

# Punktdiagramm: Schwung gegen Größe
for gender, group in people.groupby("gender"):
    plt.scatter(group["height_cm"], group["swing"], label=gender)

plt.xlabel("Größe (cm)")
plt.ylabel("Schwung des Beins (°/s)")
plt.title("Beinschwung beim Gehen")
plt.legend()
plt.show()
