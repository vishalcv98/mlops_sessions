import streamlit as st

st.title("Welcome to the car price prediction app!")

st.header("Use this to know your car value")

st.subheader("This is an ML powered app")

if st.checkbox("Show dataframe"):
    import pandas as pd
    df = pd.read_csv(r"C:\Users\swath\mlops_scaler\data\cars24-car-price-cleaned-new.csv")
    st.dataframe(df)


def get_car_age(year):
    if year < 2000:
        return "Your car is too old to sell. Please contact a dealer."
    else:
        return 2026 - year


year = st.number_input("Enter the year of manufacture of your car", min_value=1960, max_value=2026, value=2015)
age = get_car_age(year)

if st.button("Calculate age"):
    st.write(f"Your car is {age} years old.")


