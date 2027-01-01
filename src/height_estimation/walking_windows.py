import glob
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

# 5 Sekunden * 50 Messungen pro Sekunde = 250 Zeilen pro Fenster
window_size = 5 * 50

people = pd.read_csv("data/metadata/participants.csv", encoding="utf-8-sig")
#people = people.dropna(subset=["height_cm"])

# Alle Gehaufnahmen laden und in 5-Sekunden-Fenster schneiden
rows = []

for person_id in people["participant_id"]:
    person_row = people[people["participant_id"] == person_id].iloc[0]
    height = person_row["height_cm"]
    male = int(person_row["gender"] == "männlich")

    files = sorted(glob.glob(f"data/activity/walking/*_{person_id}_*.csv"))
    for file in files:
        df = pd.read_csv(file)

        # Gesamtstärke für alle drei Sensoren
        gx = df["right_thigh_gyro_x_dps"]
        gy = df["right_thigh_gyro_y_dps"]
        gz = df["right_thigh_gyro_z_dps"]
        gyro = np.sqrt(gx**2 + gy**2 + gz**2)

        tx = df["right_thigh_acc_x_g"]
        ty = df["right_thigh_acc_y_g"]
        tz = df["right_thigh_acc_z_g"]
        thigh_acc = np.sqrt(tx**2 + ty**2 + tz**2)

        rx = df["torso_acc_x_g"]
        ry = df["torso_acc_y_g"]
        rz = df["torso_acc_z_g"]
        torso_acc = np.sqrt(rx**2 + ry**2 + rz**2)

        # In 5-Sekunden-Stücke schneiden
        for start in range(0, len(df) - window_size + 1, window_size):
            end = start + window_size
            rows.append({
                "person": person_id,
                "height": height,
                "male": male,
                "swing": np.percentile(gyro[start:end], 95),
                "thigh_acc_std": thigh_acc[start:end].std(),
                "torso_acc_std": torso_acc[start:end].std(),
            })

data = pd.DataFrame(rows)

# Leave-One-Subject-Out: Jede Person einmal komplett weglassen
features = ["swing", "thigh_acc_std", "torso_acc_std", "male"]
errors = []
baseline_errors = []

for person_id in data["person"].unique():
    train = data[data["person"] != person_id]
    test = data[data["person"] == person_id]

    # Jede Person im Training gleich stark gewichten
    counts = train.groupby("person")["person"].transform("size")
    weights = 1 / counts

    # Modell trainieren
    model = RandomForestRegressor(n_estimators=200, max_depth=4, random_state=0)
    model.fit(train[features], train["height"], sample_weight=weights)

    # Schätzungen für alle Fenster dieser Person mitteln
    true_height = test["height"].iloc[0]
    guess = model.predict(test[features]).mean()
    errors.append(abs(true_height - guess))

    # Vergleich: Baseline Geschlecht (Mittelwert der anderen mit gleichem Geschlecht)
    is_male = test["male"].iloc[0]
    same_gender = train[train["male"] == is_male].groupby("person")["height"].first()
    baseline_errors.append(abs(true_height - same_gender.mean()))

print(f"{data['person'].nunique()} Personen, {len(data)} Fenster (je 5 s)")
print(f"Baseline Geschlecht: {np.mean(baseline_errors):.2f} cm Fehler")
print(f"Random Forest:       {np.mean(errors):.2f} cm Fehler")