import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="wide"
)

DATA_PATH = "Housing.csv"

@st.cache_data
def load_data():
    data = pd.read_csv(DATA_PATH)
    return data.drop_duplicates()

def prepare_features(data):
    """Apply the same feature engineering to training and prediction data."""
    data = data.copy()

    binary_cols = [
        "mainroad", "guestroom", "basement", "hotwaterheating",
        "airconditioning", "prefarea"
    ]
    for col in binary_cols:
        data[col] = data[col].map({"yes": 1, "no": 0})

    data = pd.get_dummies(
        data,
        columns=["furnishingstatus"],
        drop_first=True,
        dtype=int
    )

    data["total_rooms"] = data["bedrooms"] + data["bathrooms"]
    data["area_per_room"] = data["area"] / data["total_rooms"].replace(0, 1)
    return data

@st.cache_resource
def train_models():
    raw_df = load_data()
    transformed = prepare_features(raw_df)

    X = transformed.drop(columns=["price"])
    y = transformed["price"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    lr_model = LinearRegression()
    lr_model.fit(X_train_scaled, y_train)
    lr_preds = lr_model.predict(X_test_scaled)

    rf_model = RandomForestRegressor(n_estimators=300, random_state=42)
    rf_model.fit(X_train, y_train)
    rf_preds = rf_model.predict(X_test)

    metrics = pd.DataFrame([
        {
            "Model": "Linear Regression",
            "R² Score": r2_score(y_test, lr_preds),
            "MAE": mean_absolute_error(y_test, lr_preds),
            "RMSE": np.sqrt(mean_squared_error(y_test, lr_preds))
        },
        {
            "Model": "Random Forest",
            "R² Score": r2_score(y_test, rf_preds),
            "MAE": mean_absolute_error(y_test, rf_preds),
            "RMSE": np.sqrt(mean_squared_error(y_test, rf_preds))
        }
    ])

    # Select the model with the lowest RMSE on the held-out test set.
    best_name = metrics.sort_values("RMSE").iloc[0]["Model"]
    best_model = lr_model if best_name == "Linear Regression" else rf_model

    return {
        "X_columns": X.columns.tolist(),
        "scaler": scaler,
        "lr_model": lr_model,
        "rf_model": rf_model,
        "best_name": best_name,
        "best_model": best_model,
        "metrics": metrics,
        "y_test": y_test,
        "lr_preds": lr_preds,
        "rf_preds": rf_preds,
        "raw_df": raw_df,
        "X": X
    }

def format_inr(value):
    return f"₹{value:,.0f}"

st.title("🏠 House Price Predictor")
st.caption("Explore the housing dataset and estimate a property's price using Machine Learning.")

try:
    df = load_data()
    models = train_models()
except FileNotFoundError:
    st.error("Housing.csv was not found. Keep app.py and Housing.csv in the same project folder.")
    st.stop()
except Exception as error:
    st.error(f"Could not load or train the model: {error}")
    st.stop()

dashboard_tab, predict_tab, model_tab = st.tabs(
    ["📊 Dashboard", "🏡 Predict House Price", "🤖 Model Performance"]
)

with dashboard_tab:
    st.subheader("Dataset Overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Properties", f"{len(df):,}")
    c2.metric("Average Price", format_inr(df["price"].mean()))
    c3.metric("Minimum Price", format_inr(df["price"].min()))
    c4.metric("Maximum Price", format_inr(df["price"].max()))

    st.markdown("#### Dataset preview")
    st.dataframe(df.head(10), use_container_width=True)

    left, right = st.columns(2)
    with left:
        st.markdown("#### House Price Distribution")
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.histplot(df["price"], kde=True, ax=ax)
        ax.set_xlabel("Price")
        ax.set_ylabel("Number of properties")
        st.pyplot(fig)
        plt.close(fig)

    with right:
        st.markdown("#### Area vs House Price")
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.scatterplot(
            data=df, x="area", y="price",
            hue="furnishingstatus", alpha=0.7, ax=ax
        )
        ax.set_xlabel("Area (square feet)")
        ax.set_ylabel("Price")
        st.pyplot(fig)
        plt.close(fig)

    left, right = st.columns(2)
    with left:
        st.markdown("#### Average Price by Furnishing Status")
        avg_price = df.groupby("furnishingstatus")["price"].mean().sort_values()
        st.bar_chart(avg_price)
    with right:
        st.markdown("#### Correlation Heatmap")
        numeric_df = df.select_dtypes(include=[np.number])
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.heatmap(numeric_df.corr(), annot=True, cmap="Blues", fmt=".2f", ax=ax)
        st.pyplot(fig)
        plt.close(fig)

with predict_tab:
    st.subheader("Enter Property Details")
    st.write("Fill in the property information below and click **Predict Price**.")

    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            area = st.number_input("Area (square feet)", min_value=100, max_value=50000, value=5000, step=100)
            bedrooms = st.number_input("Bedrooms", min_value=1, max_value=10, value=3)
            bathrooms = st.number_input("Bathrooms", min_value=1, max_value=10, value=2)
            stories = st.number_input("Stories", min_value=1, max_value=4, value=2)

        with col2:
            parking = st.number_input("Parking spaces", min_value=0, max_value=5, value=1)
            furnishingstatus = st.selectbox("Furnishing status", ["furnished", "semi-furnished", "unfurnished"])
            mainroad = st.selectbox("Main road access", ["yes", "no"])
            prefarea = st.selectbox("Preferred area", ["yes", "no"])

        with col3:
            guestroom = st.selectbox("Guest room", ["yes", "no"])
            basement = st.selectbox("Basement", ["yes", "no"])
            hotwaterheating = st.selectbox("Hot water heating", ["yes", "no"])
            airconditioning = st.selectbox("Air conditioning", ["yes", "no"])

        submitted = st.form_submit_button("🔮 Predict Price", use_container_width=True)

    if submitted:
        input_df = pd.DataFrame([{
            "area": area,
            "bedrooms": bedrooms,
            "bathrooms": bathrooms,
            "stories": stories,
            "mainroad": mainroad,
            "guestroom": guestroom,
            "basement": basement,
            "hotwaterheating": hotwaterheating,
            "airconditioning": airconditioning,
            "parking": parking,
            "prefarea": prefarea,
            "furnishingstatus": furnishingstatus
        }])

        prepared_input = prepare_features(input_df)
        prepared_input = prepared_input.reindex(
            columns=models["X_columns"], fill_value=0
        )

        if models["best_name"] == "Linear Regression":
            prepared_input_scaled = models["scaler"].transform(prepared_input)
            predicted_price = models["best_model"].predict(prepared_input_scaled)[0]
        else:
            predicted_price = models["best_model"].predict(prepared_input)[0]

        st.success("Prediction completed!")
        st.metric("Estimated House Price", format_inr(predicted_price))
        st.info(
            f"Prediction generated using **{models['best_name']}**. "
            "This is an estimate based on the available dataset, not a guaranteed market price."
        )

with model_tab:
    st.subheader("Model Comparison")
    st.write("Both models are evaluated on the same 20% test split (random_state=42).")
    st.dataframe(
        models["metrics"].style.format({
            "R² Score": "{:.4f}",
            "MAE": "₹{:,.0f}",
            "RMSE": "₹{:,.0f}"
        }),
        use_container_width=True
    )
    st.success(f"Selected model based on the lowest test RMSE: {models['best_name']}")

    st.markdown("#### Actual vs Predicted (selected model)")
    if models["best_name"] == "Linear Regression":
        predictions = models["lr_preds"]
    else:
        predictions = models["rf_preds"]

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(models["y_test"], predictions, alpha=0.6)
    low = min(models["y_test"].min(), predictions.min())
    high = max(models["y_test"].max(), predictions.max())
    ax.plot([low, high], [low, high], "r--")
    ax.set_xlabel("Actual Price")
    ax.set_ylabel("Predicted Price")
    ax.set_title(f"Actual vs Predicted - {models['best_name']}")
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("#### Random Forest Feature Importance")
    importance = pd.Series(
        models["rf_model"].feature_importances_,
        index=models["X_columns"]
    ).sort_values(ascending=True)
    st.bar_chart(importance)

st.divider()
st.caption("House Price Prediction | Built with Python, Pandas, Scikit-learn, Matplotlib, Seaborn and Streamlit")
