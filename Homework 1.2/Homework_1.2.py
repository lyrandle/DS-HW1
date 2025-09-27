#imports
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

## PART 1 ##

# Raw data
data = {
    "Height_in": [65.8, 71.5, 69.4, 68.2, 67.8, 68.7, 69.8, 70.1, 67.9, 66.8],
    "Weight_lb": [112, 136, 153, 142, 144, 123, 141, 136, 112, 120],
    "Age_yr": [30, 19, 45, 22, 29, 50, 51, 23, 17, 39],
    "Grip_kg": [30, 31, 29, 28, 24, 26, 22, 20, 19, 31],
    "Frailty": ['N', 'N', 'N', 'Y', 'Y', 'N', 'Y', 'Y', 'N', 'N']
}

df_raw = pd.DataFrame(data)
df_raw.to_csv("frailty_data.csv", index=False)

# Load data
df = pd.read_csv("frailty_data.csv")

# Unit conversions
df["Height_m"] = df["Height_in"] * 0.0254
df["Weight_kg"] = df["Weight_lb"] * 0.45359237

#bmi calculation
df["BMI"] = (df["Weight_kg"] / (df["Height_m"] ** 2)).round(2)

#age group cats
def categorize_age(age):
    if age < 30:
        return "<30"
    elif 30 <= age <= 45:
        return "30-45"
    elif 46 <= age <= 60:
        return "46-60"
    else:
        return ">60"

df["AgeGroup"] = df["Age_yr"].apply(categorize_age)

#bi-encoding of frailty
df["Frailty_binary"] = df["Frailty"].map({"Y": 1, "N": 0}).astype("int8")

#one -hot encoding age
agegroup_dummies = pd.get_dummies(df["AgeGroup"], prefix="AgeGroup")
df = pd.concat([df, agegroup_dummies], axis=1)

summary_stats = df[[
    "Height_in", "Weight_lb", "Age_yr", "Grip_kg", "Height_m", "Weight_kg", "BMI"
]].agg(["mean", "median", "std"])

# Save summary to markdown
with open("findings.md", "w") as f:
    f.write("### Summary Statistics\n")
    f.write(summary_stats.to_markdown())


correlation = df["Grip_kg"].corr(df["Frailty_binary"])

with open("findings.md", "a") as f:
    f.write("\n\n### Correlation: Grip Strength vs. Frailty\n")
    f.write(f"- Pearson correlation: **{correlation:.3f}**\n")


## PART 2 ##

#raw data > data frame
df = pd.read_csv("Data file/StudentsPerformance.csv")

#preprocessing for missing values
print(df.isnull().sum()) #no missing values, moving to visualizsation

#renaming columns for simplicity
df.rename(columns={
    'math score': 'math',
    'reading score': 'reading',
    'writing score': 'writing',
    'test preparation course': 'test_prep'
}, inplace=True)

df['overall_avg'] = df[['math','reading','writing']].mean(axis=1)

#to save plots to folder
os.makedirs("report and plots", exist_ok=True)

#gender plots
plt.figure(figsize=(8,6))
data = [df[df['gender']=='male']['math'], df[df['gender']=='female']['math'],
        df[df['gender']=='male']['reading'], df[df['gender']=='female']['reading']]
plt.boxplot(data, labels=['Male-Math','Female-Math','Male-Reading','Female-Reading'])
plt.title("V1: Math vs Reading Scores by Gender")
plt.ylabel("Score")
plt.savefig("report and plots/gender plots.png")

#test prep impact
plt.figure(figsize=(6,6))
prep = [df[df['test_prep']=='completed']['math'],
        df[df['test_prep']=='none']['math']]
plt.boxplot(prep, labels=['Completed','None'])
plt.title("V2: Math Scores by Test Preparation")
plt.ylabel("Math Score")
plt.savefig("report and plots/test prep impact.png")

#lunch type
avg_by_lunch = df.groupby("lunch")['overall_avg'].mean()
plt.figure(figsize=(6,6))
plt.bar(avg_by_lunch.index, avg_by_lunch.values, color=['lightgreen','lightcoral'])
plt.title("V3: Average Overall Performance by Lunch Type")
plt.ylabel("Mean Overall Average Score")
plt.savefig("report and plots/lunch type.png")

#subject correlations
corr = df[['math','reading','writing']].corr()
plt.figure(figsize=(6,5))
plt.imshow(corr, cmap='coolwarm', vmin=-1, vmax=1)
plt.colorbar(label="Correlation")
plt.xticks(range(len(corr)), corr.columns)
plt.yticks(range(len(corr)), corr.columns)
plt.savefig("report and plots/subject correlations.png")

#math v. reading
plt.figure(figsize=(8,6))
colors = {"completed":"blue", "none":"orange"}
for group, subset in df.groupby("test_prep"):
    plt.scatter(subset['reading'], subset['math'],
                alpha=0.6, label=f"{group} (n={len(subset)})", color=colors[group])
    
    # Fit line
    m, b = np.polyfit(subset['reading'], subset['math'], 1)
    x_vals = np.linspace(subset['reading'].min(), subset['reading'].max(), 100)
    plt.plot(x_vals, m*x_vals+b, color=colors[group], linewidth=2)

plt.xlabel("Reading Score")
plt.ylabel("Math Score")
plt.title("V5: Math vs Reading with Trend Lines by Test Prep")
plt.legend()
plt.savefig("report and plots/math v reading.png")


