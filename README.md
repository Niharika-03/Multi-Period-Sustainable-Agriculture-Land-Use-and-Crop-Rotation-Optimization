# Multi-Period Sustainable Agriculture Land-Use and Crop Rotation Optimization

## Project Overview

This project combines Machine Learning and Mathematical Optimization to support sustainable agricultural planning. It predicts crop yield using historical agricultural data and optimizes land allocation across multiple years based on estimated profit, land availability, water requirements, and crop rotation constraints.

## Objectives

- Predict crop yield using Machine Learning models.
- Compare different models and select a suitable model.
- Optimize crop allocation across multiple years.
- Consider land, water, profit, and crop rotation constraints.
- Provide an interactive dashboard for viewing crop planning results.

## Dataset

The project uses a historical Indian agricultural crop-yield dataset.

- **Records:** 19,689
- **Crops:** 55
- **States:** 30
- **Years:** 1997–2020
- **Target variable:** Yield

The `Production` column was excluded from model training to avoid data leakage.

## Machine Learning Models

Three regression models were trained and evaluated:

1. Linear Regression
2. Random Forest
3. XGBoost

XGBoost was selected for the optimization stage based on its overall performance.

## Optimization

Mixed-Integer Linear Programming (MILP) is implemented using **PuLP** and the **CBC Solver**.

The optimization aims to maximize estimated agricultural profit while considering:

- Total available land
- Water availability
- Maximum crop allocation
- Crop rotation
- Legume rotation

The planning process considers eight crops: Rice, Maize, Wheat, Bajra, Jowar, Ragi, Soyabean, and Sugarcane.

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- XGBoost
- PuLP
- CBC Solver
- Flask
- HTML and CSS

## Project Structure

```text
sustainable_agriculture/
│
├── data/
│   ├── raw/
│   │   └── crop_yield.csv
│   └── planning_parameters.csv
│
├── models/
│   └── best_model.pkl
│
├── templates/
│
├── app.py
├── train.py
├── optimize.py
├── data_analysis.py
├── requirements.txt
├── README.md
└── .gitignore
```

## How to Run

1. Clone the repository:

```bash
git clone YOUR_REPOSITORY_URL
```

2. Navigate to the project folder:

```bash
cd sustainable_agriculture
```

3. Create and activate a virtual environment:

```bash
python -m venv venv
venv\Scripts\activate
```

4. Install the required packages:

```bash
pip install -r requirements.txt
```

5. Run the Flask application:

```bash
python app.py
```

6. Open the local URL displayed in the terminal to access the dashboard.

## Output

The dashboard displays:

- Selected Machine Learning model
- Predicted crop yield
- Multi-year crop allocation
- Estimated agricultural profit
- Land and water usage
- Optimization constraints

## Conclusion

This project demonstrates how Machine Learning and Mathematical Optimization can be combined to support multi-year agricultural planning. It helps generate crop allocation plans while considering profitability and resource-use constraints.

**Note:** Yield predictions and profit values are estimates based on historical data and planning assumptions. They are not guaranteed real-world outcomes.
