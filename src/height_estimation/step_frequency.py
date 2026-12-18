import glob

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Personen laden
people = pd.read_csv("data/metadata/participants.csv", encoding="utf-8-sig")
people = people.dropna(subset=["height_cm"])

walking_files = glob.glob("data/activity/walking/*.csv")
ids = [f.split("_")[1] for f in walking_files]
people = people[people["participant_id"].isin(ids)]

# Schrittfrequenz für jede Person berechnen
step_freqs = []

for person in people["participant_id"]:
    freqs = []

    for file in glob.glob(f"data/activity/walking/*_{person}_*.csv"):
        df = pd.read_csv(file)

        # Drei Achsen zu einer Gesamtstärke zusammenrechnen
        x = df["right_thigh_gyro_x_dps"]
        y = df["right_thigh_gyro_y_dps"]
        z = df["right_thigh_gyro_z_dps"]
        signal = np.sqrt(x**2 + y**2 + z**2)
        signal = signal - signal.mean()

        # FFT: welche Frequenz ist am stärksten?
        strength = np.abs(np.fft.rfft(signal))
        freq = np.fft.rfftfreq(len(signal), d=1 / 50)  # 50 Messungen pro Sekunde

        # Nur zwischen 0.5 und 1.5 Schritten pro Sekunde suchen
        ok = (freq > 0.5) & (freq < 1.5)
        freqs.append(freq[ok][strength[ok].argmax()])

    # Mittelwert über alle Dateien der Person
    step_freqs.append(np.mean(freqs))

people["step_freq"] = step_freqs
print(people[["participant_id", "gender", "height_cm", "step_freq"]])

# Korrelation: gesamt und je Geschlecht
print()
print("Korrelation gesamt:", round(people["height_cm"].corr(people["step_freq"]), 2))
for gender, group in people.groupby("gender"):
    print(f"Korrelation {gender}:", round(group["height_cm"].corr(group["step_freq"]), 2))

# Punktdiagramm, eine Farbe pro Geschlecht
for gender, group in people.groupby("gender"):
    plt.scatter(group["height_cm"], group["step_freq"], label=gender)

plt.xlabel("Größe (cm)")
plt.ylabel("Schritte pro Sekunde (rechtes Bein)")
plt.title("Schrittfrequenz beim Gehen")
plt.legend()
plt.show()
