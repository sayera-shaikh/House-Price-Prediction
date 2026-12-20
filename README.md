# 🏠 House Price Prediction Using Machine Learning

## 1. Project Overview

The House Price Prediction project is a Machine Learning application designed to estimate house prices based on different property features.

The project uses Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn and Streamlit to perform data analysis, train machine learning models, compare their performance and build an interactive web application.

## 2. Business Objective

The main objective is to predict house prices using property-related information such as:

- Area
- Number of bedrooms
- Number of bathrooms
- Number of stories
- Parking facilities
- Furnishing status
- Main road access
- Basement
- Air conditioning

The application helps users understand how different property features influence house prices and provides an estimated price.

## 3. Dataset Description

- Dataset Name: Housing.csv
- Total Records: 545
- Total Columns: 13
- Target Variable: Price

The dataset contains numerical and categorical information about residential properties.

## 4. Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Visual Studio Code
- GitHub

## 5. Project Workflow

1. Data Collection
2. Data Loading
3. Data Cleaning and Preprocessing
4. Exploratory Data Analysis (EDA)
5. Data Visualization
6. Feature Selection
7. Train-Test Split
8. Model Training
9. Model Evaluation
10. Model Comparison
11. Streamlit Application Development

## 6. Machine Learning Algorithms

Two Machine Learning algorithms were implemented:

### Linear Regression

Linear Regression is a supervised Machine Learning algorithm used to predict continuous numerical values.

It identifies the relationship between property features and house prices.

### Random Forest Regressor

Random Forest is an ensemble learning algorithm that combines multiple decision trees to predict house prices.

It can capture complex relationships between input features and the target variable.

## 7. Model Performance Comparison

Both models were evaluated using the same 20% test split with random_state=42.

| Evaluation Metric | Linear Regression | Random Forest |
|---|---:|---:|
| R² Score | 0.6583 | 0.5982 |
| MAE | ₹966,320 | ₹1,044,087 |
| RMSE | ₹1,314,226 | ₹1,425,117 |

### Best Model

Linear Regression was selected as the final model because it achieved a higher R² score and lower MAE and RMSE on the test dataset.

## 8. Dashboard Features

The Streamlit application includes three main sections:

### Dashboard
- Dataset overview
- Total properties
- Average house price
- Minimum house price
- Maximum house price
- Dataset preview
- Data visualization

### Predict House Price
- User input for property features
- Interactive prediction form
- Estimated house price
- Prediction using the selected Linear Regression model

### Model Performance
- Linear Regression vs Random Forest comparison
- R² Score
- MAE
- RMSE
- Actual vs Predicted visualization
- Feature importance visualization

## 9. Business Problems Identified

- Difficulty in estimating property prices accurately.
- Different property features influence house prices.
- Manual price estimation can be inconsistent.
- Understanding the relationship between property features and prices can be challenging.

## 10. Challenges Faced and Solutions

### Challenge 1: Dataset Understanding
Understanding the different numerical and categorical columns.

**Solution:** Performed data exploration and examined the dataset structure.

### Challenge 2: Model Selection
Choosing the most suitable algorithm for house price prediction.

**Solution:** Trained and compared Linear Regression and Random Forest using evaluation metrics.

### Challenge 3: Model Evaluation
Understanding prediction errors and model performance.

**Solution:** Used R² Score, MAE and RMSE for model evaluation.

### Challenge 4: Application Development
Making the Machine Learning model accessible through a user-friendly interface.

**Solution:** Developed an interactive Streamlit dashboard.

## 11. Key Insights

- Area is an important factor influencing house prices.
- Property features such as bedrooms, bathrooms and parking also contribute to price differences.
- Linear Regression performed better than Random Forest on the selected test dataset.
- The Actual vs Predicted chart helps visualize prediction performance.
- The feature importance chart helps understand the contribution of different features.

## 12. Business Recommendations

- Consider property area and other important features when estimating prices.
- Use reliable and updated housing data for better predictions.
- Evaluate multiple Machine Learning algorithms before selecting a final model.
- Improve the model by collecting more property records and relevant features.
- Use the prediction application as a supporting tool for preliminary price estimation.

## 13. Conclusion

This project demonstrates how Machine Learning can be used to estimate house prices based on property characteristics.

Both Linear Regression and Random Forest were implemented and evaluated. Linear Regression achieved better test performance among the two models.

An interactive Streamlit dashboard was also developed to explore the dataset, compare model performance and generate house price predictions.

This project provided practical experience in data analysis, visualization, Machine Learning model development and application deployment.

## 14. How to Run the Project

### Step 1: Clone the Repository

```bash
git clone https://github.com/sayera-shaikh/House-Price-Prediction.git
```

### Step 2: Open the Project Folder

```bash
cd House-Price-Prediction
```

### Step 3: Install Required Libraries

```bash
pip install -r requirements.txt
```

### Step 4: Run the Streamlit Application

```bash
streamlit run app.py
```

### Step 5: Open the Application

Open the local URL displayed in the terminal, usually:

http://localhost:8501

## 15. Project Limitations

- This is an educational Machine Learning project, not a professional property valuation tool.
- Model performance depends on the available dataset.
- The dataset has a limited number of property records.
- Location, market trends and other external factors are not fully represented.

## 16. Author

**Sayera Bano Shaikh**

Data Science | Machine Learning | Python | Data Analytics

GitHub: https://github.com/sayera-shaikh
## 15. Project Visualizations

### 1. Actual vs Predicted House Prices
![Actual vs Predicted](Images/actual_vs_predicted.png)

### 2. Area vs Price
![Area vs Price](Images/area_vs_price.png)

### 3. Correlation Heatmap
![Correlation Heatmap](Images/correlation_heatmap.png)

### 4. Feature Importance
![Feature Importance](Images/feature_importance.png)

### 5. Price Distribution
![Price Distribution](Images/price_distribution.png)