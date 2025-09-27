#imports
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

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


