from pathlib import Path
import joblib
import pandas as pd
from pulp import (
    LpProblem, LpMaximize, LpVariable,
    lpSum, value, PULP_CBC_CMD, LpStatus
)

ROOT = Path(__file__).resolve().parent

df = pd.read_csv(ROOT / "data/raw/crop_yield.csv")
params = pd.read_csv(ROOT / "data/planning_parameters.csv")
model = joblib.load(ROOT / "models/best_model.pkl")


for col in ["Crop", "State", "Season"]:
    df[col] = df[col].astype(str).str.strip()

params["Crop"] = params["Crop"].astype(str).str.strip()


def optimize_plan(state, season, start_year, planning_years,
                  total_land, total_water, max_crop_percent):

    years = list(range(start_year, start_year + planning_years))
    crops = params["Crop"].tolist()

    max_area = total_land * max_crop_percent / 100

    prediction = {}
    profit = {}
    water = {}

    # Yield prediction
    for year in years:

        prediction[year] = {}
        profit[year] = {}
        water[year] = {}

        for _, p in params.iterrows():

            crop = p["Crop"]

            data = df[
                (df["Crop"] == crop) &
                (df["State"] == state) &
                (df["Season"] == season)
            ]

            if data.empty:
                data = df[df["Crop"] == crop]

            if data.empty:
                continue

            x = pd.DataFrame([{
                "Crop": crop,
                "Crop_Year": year,
                "Season": season,
                "State": state,
                "Area": data["Area"].median(),
                "Annual_Rainfall": data["Annual_Rainfall"].median(),
                "Fertilizer": data["Fertilizer"].median(),
                "Pesticide": data["Pesticide"].median()
            }])

            y = max(float(model.predict(x)[0]), 0)

            prediction[year][crop] = y

            profit[year][crop] = (
                y * 10 *
                (p["Price_Rs_per_Quintal"] -
                 p["Cost_Rs_per_Quintal"])
            )

            water[year][crop] = (
                p["Water_Requirement_mm"] * 10
            )

    # Optimization
    problem = LpProblem(
        "Sustainable_Crop_Planning",
        LpMaximize
    )

    area = {}
    plant = {}

    for y in years:
        for c in crops:

            if c not in profit[y]:
                continue

            area[y, c] = LpVariable(
                f"area_{y}_{c}", 0, max_area
            )

            plant[y, c] = LpVariable(
                f"plant_{y}_{c}",
                cat="Binary"
            )

            problem += (
                area[y, c] <= max_area * plant[y, c]
            )

    # Maximize profit
    problem += lpSum(
        area[y, c] * profit[y][c]
        for y, c in area
    )

    # Land and water limits
    for y in years:

        problem += lpSum(
            area[y, c]
            for c in crops
            if (y, c) in area
        ) <= total_land

        problem += lpSum(
            area[y, c] * water[y][c]
            for c in crops
            if (y, c) in area
        ) <= total_water

    # Crop rotation
    for y1, y2 in zip(years[:-1], years[1:]):

        for c in crops:

            if (y1, c) in plant and (y2, c) in plant:

                problem += (
                    plant[y1, c] +
                    plant[y2, c] <= 1
                )

    # Nutrient-supporting crop rotation
    demanding = [
        "Rice",
        "Maize",
        "Wheat",
        "Sugarcane"
    ]

    for y1, y2 in zip(years[:-1], years[1:]):

        heavy_area = lpSum(
            area[y1, c]
            for c in demanding
            if (y1, c) in area
        )

        if (y2, "Soyabean") in area:

            problem += (
                area[y2, "Soyabean"]
                >= 0.5 * heavy_area
            )

    # Solve
    problem.solve(PULP_CBC_CMD(msg=False))

    if LpStatus[problem.status] != "Optimal":
        return {
            "years": years,
            "after": [],
            "after_profit": 0,
            "rotation_ok": False
        }

    # Results
    result = []
    total_profit = 0

    for y, c in area:

        a = value(area[y, c])

        if a and a > 0.01:

            total_profit += a * profit[y][c]

            result.append({
                "year": y,
                "crop": c,
                "hectares": round(a, 2),
                "yield": round(prediction[y][c], 2),
                "water": round(water[y][c] / 10, 0)
            })

    return {
        "years": years,
        "after": result,
        "after_profit": round(total_profit, 2),
        "rotation_ok": True
    }