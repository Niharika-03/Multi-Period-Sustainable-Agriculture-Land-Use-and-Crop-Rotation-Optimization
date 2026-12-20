from flask import Flask, render_template, request
import pandas as pd

from optimize import optimize_plan


app = Flask(__name__)


# ============================================================
# LOAD STATES AND SEASONS
# ============================================================

df = pd.read_csv(
    "data/raw/crop_yield.csv"
)

states = sorted(
    df["State"]
    .dropna()
    .unique()
    .tolist()
)

seasons = sorted(
    df["Season"]
    .dropna()
    .unique()
    .tolist()
)


# ============================================================
# HOME PAGE
# ============================================================

@app.route(
    "/",
    methods=["GET", "POST"]
)
def home():

    result = None


    # Default inputs
    inputs = {

        "state":
            "Karnataka",

        "season":
            "Kharif",

        "start_year":
            2021,

        "planning_years":
            3,

        "total_land":
            100,

        "total_water":
            1200000,

        "max_crop_percent":
            40

    }


    # ========================================================
    # WHEN USER CLICKS OPTIMIZE
    # ========================================================

    if request.method == "POST":

        inputs = {

            "state":
                request.form[
                    "state"
                ],

            "season":
                request.form[
                    "season"
                ],

            "start_year":
                int(
                    request.form[
                        "start_year"
                    ]
                ),

            "planning_years":
                int(
                    request.form[
                        "planning_years"
                    ]
                ),

            "total_land":
                float(
                    request.form[
                        "total_land"
                    ]
                ),

            "total_water":
                float(
                    request.form[
                        "total_water"
                    ]
                ),

            "max_crop_percent":
                float(
                    request.form[
                        "max_crop_percent"
                    ]
                )

        }


        # Run optimization
        result = optimize_plan(

            inputs["state"],

            inputs["season"],

            inputs["start_year"],

            inputs["planning_years"],

            inputs["total_land"],

            inputs["total_water"],

            inputs["max_crop_percent"]

        )


    # ========================================================
    # SEND RESULT TO HTML
    # ========================================================

    return render_template(

        "index.html",

        result=result,

        inputs=inputs,

        states=states,

        seasons=seasons

    )


# ============================================================
# RUN FLASK
# ============================================================

if __name__ == "__main__":

    app.run(
        debug=True
    )