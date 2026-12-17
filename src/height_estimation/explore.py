import glob

import matplotlib.pyplot as plt
import pandas as pd

# Personen laden
people = pd.read_csv("data/metadata/participants.csv", encoding="utf-8-sig")

# Personen ohne Größe raus
people = people.dropna(subset=["height_cm"])

# Nur Personen behalten, die auch Gehdaten haben
walking_files = glob.glob("data/activity/walking/*.csv")
ids = [f.split("_")[1] for f in walking_files]
people = people[people["participant_id"].isin(ids)]

print(people[["participant_id", "gender", "height_cm"]])
print(people.groupby("gender")["height_cm"].mean())

# Histogramm der Größen
plt.figure()
plt.hist(people["height_cm"], bins=10)
plt.xlabel("Größe (cm)")
plt.ylabel("Anzahl")
plt.title("Körpergrößen")

# Kleinste und größte Person
small = people.loc[people["height_cm"].idxmin(), "participant_id"]
tall = people.loc[people["height_cm"].idxmax(), "participant_id"]

# Für beide 10 Sekunden Gehen plotten (rechter Oberschenkel)
for person in [small, tall]:
    file = glob.glob(f"data/activity/walking/*_{person}_*.csv")[0]
    df = pd.read_csv(file)
    df = df.head(500)  # 500 Zeilen = 10 Sekunden

    plt.figure()
    plt.plot(df["time_s"], df["right_thigh_gyro_x_dps"], label="x")
    plt.plot(df["time_s"], df["right_thigh_gyro_y_dps"], label="y")
    plt.plot(df["time_s"], df["right_thigh_gyro_z_dps"], label="z")
    plt.xlabel("Zeit (s)")
    plt.ylabel("Drehrate (°/s)")
    plt.title(f"Gehen - {person}")
    plt.legend()

plt.show()
