import pandas as pd

df = pd.read_csv("data/raw/crop_yield.csv")

print("=" * 60)
print("FINAL AGRICULTURAL DATA ANALYSIS")
print("=" * 60)

# --------------------------------------------------
# 1. Basic information
# --------------------------------------------------

print("\nDataset shape:")
print(df.shape)

print("\nYear range:")
print(df["Crop_Year"].min(), "to", df["Crop_Year"].max())


# --------------------------------------------------
# 2. Yield distribution
# --------------------------------------------------

print("\nYield statistics:")
print(df["Yield"].describe())


# --------------------------------------------------
# 3. Extreme yield records
# --------------------------------------------------

print("\nCrops with Yield > 1000:")

print(
    df[df["Yield"] > 1000]
    .groupby("Crop")
    .size()
    .sort_values(ascending=False)
    .head(15)
)


# --------------------------------------------------
# 4. Average yield by crop
# --------------------------------------------------

print("\nAverage yield by crop:")

print(
    df.groupby("Crop")["Yield"]
    .mean()
    .sort_values(ascending=False)
    .head(20)
    .round(2)
)


# --------------------------------------------------
# 5. Median yield by crop
# --------------------------------------------------

print("\nMedian yield by crop:")

print(
    df.groupby("Crop")["Yield"]
    .median()
    .sort_values(ascending=False)
    .head(20)
    .round(2)
)


# --------------------------------------------------
# 6. Crop frequency
# --------------------------------------------------

print("\nNumber of records by crop:")

print(
    df["Crop"]
    .value_counts()
    .head(20)
)


# --------------------------------------------------
# 7. Season distribution
# --------------------------------------------------

print("\nSeason distribution:")

print(df["Season"].value_counts())


# --------------------------------------------------
# 8. State distribution
# --------------------------------------------------

print("\nState distribution:")

print(
    df["State"]
    .value_counts()
    .head(15)
)


# --------------------------------------------------
# 9. Production vs Area relationship
# --------------------------------------------------

print("\nProduction / Area statistics:")

calculated_yield = df["Production"] / df["Area"]

print(calculated_yield.describe())


# --------------------------------------------------
# 10. Zero yield
# --------------------------------------------------

print("\nZero-yield records:")
print((df["Yield"] == 0).sum())


# --------------------------------------------------
# 11. Missing values
# --------------------------------------------------

print("\nMissing values:")

print(df.isnull().sum())


print("\n" + "=" * 60)
print("FINAL ANALYSIS COMPLETE")
print("=" * 60)