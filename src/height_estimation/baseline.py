import glob

import pandas as pd

# Personen laden 
people = pd.read_csv("data/metadata/participants.csv", encoding="utf-8-sig")
people = people.dropna(subset=["height_cm"])

walking_files = glob.glob("data/activity/walking/*.csv")
ids = [f.split("_")[1] for f in walking_files]
people = people[people["participant_id"].isin(ids)]

# Leave-One-Subject-Out:
# Eine Person wird weggelassen, mit den anderen wird geraten.
# Das machen wir für jede Person einmal
errors_mean = []
errors_gender = []

for i, person in people.iterrows():
    others = people.drop(i)

    # Baseline 1:Durchschnitt der anderen raten
    guess_mean = others["height_cm"].mean()

    # Baseline 2:Durchschnitt der anderen mit gleichem Geschlecht raten
    same_gender = others[others["gender"] == person["gender"]]
    guess_gender = same_gender["height_cm"].mean()

    # Wie weit liegen wir daneben? (in cm)
    errors_mean.append(abs(person["height_cm"] - guess_mean))
    errors_gender.append(abs(person["height_cm"] - guess_gender))

# Mittlerer Fehler über alle Personen
print(f"Baseline Durchschnitt: {sum(errors_mean) / len(errors_mean):.1f} cm Fehler")
print(f"Baseline Geschlecht:   {sum(errors_gender) / len(errors_gender):.1f} cm Fehler")
