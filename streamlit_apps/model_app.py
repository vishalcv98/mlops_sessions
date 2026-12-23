"""Customer-facing car valuation app.

Run from the project root:  streamlit run streamlit_apps/model_app.py
"""
import datetime
import pickle
from html import escape
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.base import clone
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "xgb_car_price_model.pkl"
DATA_PATH = ROOT / "data" / "cars24-car-price-cleaned-new.csv"

# Must match the column order used in scripts/train_model.py
FEATURES = ["km_driven", "mileage", "age", "Petrol", "Diesel", "Electric"]

# The model has no CNG/LPG column: those cars were trained with all three fuel flags at 0.
FUELS = ["Petrol", "Diesel", "CNG / LPG", "Electric"]

# Same age definition as scripts/data_preprocessing.py
CURRENT_YEAR = datetime.datetime.now().year

# Outside these ages there are too few past sales for a usable estimate
# (the model prices most 0-2 year old cars at zero).
MIN_AGE, MAX_AGE = 3, 20

ACCENT = "#cb3a45"  # close to Streamlit's own red, so the chart matches the controls

st.set_page_config(page_title="What is your car worth?", page_icon="🚗", layout="wide")

st.markdown(
    """
    <style>
      .block-container { max-width: 1120px; padding-top: 3.2rem; }
      .hero h1 { font-size: 2.7rem; line-height: 1.12; font-weight: 750;
                  letter-spacing: -0.02em; margin: 0; padding: 0; }
      .hero p { font-size: 1.1rem; opacity: .75; margin: .7rem 0 1.4rem; max-width: 60ch; }
      .facts { display: flex; flex-wrap: wrap; gap: .6rem 2.6rem; margin-bottom: 1.2rem; }
      .facts b { display: block; font-size: 1.45rem; font-weight: 700; }
      .facts span { font-size: .9rem; opacity: .7; }
      .price { background: #2b2d33; color: #fff; border-radius: 14px; padding: 1.5rem 1.6rem; }
      .price .label { font-size: .95rem; opacity: .85; }
      .price .value { font-size: 3rem; font-weight: 750; line-height: 1.15; letter-spacing: -0.02em; }
      .price .range { font-size: 1rem; margin-top: .35rem; }
      .price .note { font-size: .85rem; opacity: .8; margin-top: .25rem; }
      .car-price { font-size: 1.45rem; font-weight: 700; line-height: 1.2; }
      .car-name { font-weight: 600; margin: .15rem 0 .3rem; min-height: 3.2em; }
      .car-meta { font-size: .88rem; opacity: .75; padding-bottom: .9rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- data & model

BRAND_NAMES = {"BMW": "BMW", "MG": "MG", "DC": "DC", "LAND": "Land Rover",
               "OPELCORSA": "Opel Corsa", "MERCEDES-AMG": "Mercedes-AMG"}
ACRONYMS = {"BSIV", "BSIII", "BSVI", "CRDI", "VTEC", "DTEC", "DDIS", "SHVS", "VTVT"}
# Model names where the first word alone would mix up different cars
TWO_WORD_MODELS = ("SWIFT DZIRE", "WAGON R", "GRAND I10", "VITARA BREZZA", "INNOVA CRYSTA",
                   "ALTO K10", "ALTO 800", "ROVER RANGE", "ROVER DISCOVERY", "ROVER FREELANDER")


def brand_name(make):
    return BRAND_NAMES.get(make, make.title())


def model_name(model):
    """'SWIFT DZIRE VXI' -> 'Swift Dzire VXI'"""
    words = model.removeprefix("ROVER ").split()
    return " ".join(
        w if len(w) <= 3 or any(c.isdigit() for c in w) or w in ACRONYMS else w.capitalize()
        for w in words)


def model_family(model):
    return next((m for m in TWO_WORD_MODELS if model.startswith(m)), model.split()[0])


@st.cache_resource
def load_model():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_sales():
    df = pd.read_csv(DATA_PATH).drop_duplicates().reset_index(drop=True)
    df["fuel"] = np.select(
        [df["Petrol"] == 1, df["Diesel"] == 1, df["Electric"] == 1],
        ["Petrol", "Diesel", "Electric"], default="CNG / LPG")
    df["gearbox"] = np.where(df["Manual"] == 1, "Manual", "Automatic")
    df["brand"] = df["make"].map(brand_name)
    df["family"] = df["model"].map(model_family)
    df["title"] = df["brand"] + " " + df["model"].map(model_name)
    df["age"] = df["age"].astype(int)
    return df


@st.cache_data
def measure_accuracy():
    """Refit the same model on 80% of sales and score it on the other 20%.

    Gives the typical error and, per age group, how far actual prices fell from
    the estimate for the middle 80% of cars. Never uses the saved model's own
    training rows, which would look better than reality.
    """
    df = load_sales()
    train, test = train_test_split(df, test_size=0.2, random_state=42)
    fitted = clone(load_model()).fit(train[FEATURES], train["selling_price"])
    pred = np.clip(fitted.predict(test[FEATURES]), df["selling_price"].min(), None)
    error = float(((test["selling_price"] - pred).abs() / test["selling_price"]).median())
    ratio = test["selling_price"] / pred
    spread = {
        limit: tuple(ratio[test["age"].between(low, limit)].quantile([0.1, 0.9]))
        for low, limit in [(0, 8), (9, 12), (13, 99)]
    }
    return error, spread


for path, fix in [(MODEL_PATH, "Run `python scripts/train_model.py` to create it."),
                  (DATA_PATH, "Add the sales CSV to the `data` folder.")]:
    if not path.exists():
        st.error(f"Missing file: `{path.relative_to(ROOT)}`. {fix}")
        st.stop()

sales = load_sales()
typical_error, spread_by_age = measure_accuracy()
PRICE_FLOOR = float(sales["selling_price"].min())
PRICE_CAP = float(sales["selling_price"].max())  # prices in the data are capped here


def lakh(value):
    if value >= PRICE_CAP - 0.01:
        return f"₹{PRICE_CAP:.1f} lakh or more"
    return f"₹{value:.2f} lakh"


def predict_price(km, mileage, age, fuel):
    X = pd.DataFrame([{
        "km_driven": km, "mileage": mileage, "age": age,
        "Petrol": int(fuel == "Petrol"),
        "Diesel": int(fuel == "Diesel"),
        "Electric": int(fuel == "Electric"),
    }])[FEATURES]
    return float(np.clip(load_model().predict(X)[0], PRICE_FLOOR, PRICE_CAP))


def similar_sales(make, model, km, mileage, age, fuel, n=6):
    """Closest past sales: same model if known, else same brand, else any brand."""
    near = sales[(sales["fuel"] == fuel) & sales["age"].between(age - 3, age + 3)]
    levels = []
    if model:
        family = model_family(model)
        levels.append((near[(near["make"] == make) & (near["family"] == family)],
                       f"{brand_name(make)} {model_name(family)}"))
    if make:
        levels.append((near[near["make"] == make], brand_name(make)))
    levels.append((near, None))
    pool, label = next(((p, l) for p, l in levels if len(p) >= 3), levels[-1])
    distance = ((pool["age"] - age).abs() / 2
                + (pool["km_driven"] - km).abs() / 30000
                + (pool["mileage"] - mileage).abs() / 4
                + (pool["model"] != model))
    return pool.loc[distance.sort_values(kind="stable").index[:n]], label


def car_cards(cars, columns):
    for start in range(0, len(cars), columns):
        row = cars.iloc[start:start + columns]
        for col, car in zip(st.columns(columns), row.itertuples()):
            col.container(border=True).markdown(
                f"""<div class="car-price">{lakh(car.selling_price)}</div>
                <div class="car-name">{escape(car.title)}</div>
                <div class="car-meta">{car.age} years old · {car.km_driven:,} km<br>
                {car.fuel} · {car.gearbox}</div>""",
                unsafe_allow_html=True)


# ------------------------------------------------------------------ form state


@st.cache_data
def example_cars():
    """One typical real sale for each of a few well-known models."""
    picks = {}
    for make, family in [("MARUTI", "SWIFT"), ("HYUNDAI", "CRETA"),
                         ("HONDA", "CITY"), ("TOYOTA", "INNOVA")]:
        cars = sales[(sales["make"] == make) & (sales["family"] == family)]
        if cars.empty:
            continue
        cars = cars[cars["model"] == cars["model"].mode()[0]]
        off = ((cars["age"] - cars["age"].median()).abs()
               + (cars["km_driven"] - cars["km_driven"].median()).abs() / 10000)
        car = cars.loc[off.idxmin()]
        picks[f"{car['brand']} {model_name(family)}"] = car.to_dict()
    return picks


def fill_form(car):
    st.session_state.update(
        make=car["make"], model=car["model"], fuel=car["fuel"],
        year=CURRENT_YEAR - int(np.clip(car["age"], MIN_AGE, MAX_AGE)),
        km=int(car["km_driven"]), mileage=float(car["mileage"]))


def on_example():
    if st.session_state.example:
        fill_form(example_cars()[st.session_state.example])
        st.session_state.show_result = True


def on_make():
    st.session_state.model = None


def on_model():
    """Fill in the fuel and mileage that are usual for the chosen model."""
    cars = sales[(sales["make"] == st.session_state.make)
                 & (sales["model"] == st.session_state.model)]
    if not cars.empty:
        st.session_state.fuel = cars["fuel"].mode()[0]
        st.session_state.mileage = round(float(cars["mileage"].median()), 1)


if "km" not in st.session_state:
    st.session_state.update(make=None, model=None, fuel="Petrol", year=CURRENT_YEAR - 8,
                            km=50000, mileage=19.0, show_result=False)

# ------------------------------------------------------------------------ page

st.markdown(
    f"""
    <div class="hero">
      <h1>Know what your car is worth before you sell it</h1>
      <p>Tell us a few details and get a price in seconds, next to what
         similar cars really sold for.</p>
    </div>
    <div class="facts">
      <div><b>{len(sales):,}</b><span>past sales behind every price</span></div>
      <div><b>{sales['make'].nunique()}</b><span>brands, from Maruti to Mercedes</span></div>
      <div><b>Within {typical_error:.0%}</b><span>of the sale price for half of cars tested</span></div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_price, tab_sales = st.tabs(["Price my car", "See past sales"])

with tab_price:
    form, result = st.columns([1, 1], gap="large")

    with form:
        st.pills("Try an example", list(example_cars()), key="example", on_change=on_example)

        makes = sales["make"].value_counts().index.tolist()
        c1, c2 = st.columns(2)
        make = c1.selectbox("Brand", makes, key="make", index=None, format_func=brand_name,
                            placeholder="Choose a brand", on_change=on_make)
        models = sales.loc[sales["make"] == make, "model"].value_counts().index.tolist()
        model = c2.selectbox("Model", models, key="model", index=None, format_func=model_name,
                             placeholder="Type to search", disabled=not make, on_change=on_model)

        c1, c2 = st.columns(2)
        year = c1.selectbox("Year of manufacture",
                            range(CURRENT_YEAR - MIN_AGE, CURRENT_YEAR - MAX_AGE - 1, -1), key="year",
                            help=f"We can price cars from {CURRENT_YEAR - MAX_AGE} to "
                                 f"{CURRENT_YEAR - MIN_AGE}. Outside that there are too few past sales.")
        km = c2.number_input("Kilometres driven", 100, 500000, step=1000, key="km")

        fuel = st.radio("Fuel", FUELS, key="fuel", horizontal=True)
        mileage = st.number_input("Mileage (km per litre)", 4.0, 120.0, step=0.5, key="mileage",
                                  help="Not sure? Choose your model above and we fill in its usual mileage.")

        if st.button("Get my price", type="primary", width="stretch"):
            st.session_state.show_result = True

    age = CURRENT_YEAR - year

    with result:
        if not st.session_state.show_result:
            with st.container(border=True):
                st.markdown("#### Your price will appear here")
                st.write("You will see an estimate in lakhs, the range similar cars sold in, "
                         "and real past sales to compare with.")
                st.caption("Fill in the form, or pick an example to see how it works.")
        else:
            price = predict_price(km, mileage, age, fuel)
            comps, comp_label = similar_sales(make, model, km, mileage, age, fuel)
            low_ratio, high_ratio = next(r for limit, r in spread_by_age.items() if age <= limit)
            low = max(price * low_ratio, PRICE_FLOOR)
            high = min(price * high_ratio, PRICE_CAP)

            if fuel == "Electric":
                range_html = '<div class="range">Rough guide only</div>'
            else:
                range_html = (f'<div class="range">Likely between ₹{low:.2f} and {lakh(high)}</div>'
                              '<div class="note">About 8 in 10 cars of this age sold within this range '
                              'of our estimate.</div>')
            st.markdown(
                f"""<div class="price"><div class="label">Estimated selling price</div>
                <div class="value">{lakh(price)}</div>{range_html}</div>""",
                unsafe_allow_html=True)
            st.write("")

            if fuel == "Electric":
                st.warning(f"We have only {int((sales['fuel'] == 'Electric').sum())} electric and hybrid "
                           "sales on record, so treat this price as a rough guide.")
            if km > 200000:
                st.info("Few cars in our records have been driven this far, so the price is less certain.")

            if make and comp_label and not comps.empty:
                mid = comps["selling_price"].median()
                st.metric(f"Middle price of the {len(comps)} closest {comp_label} sales", lakh(mid))
                if not low <= mid <= high:
                    st.info(f"These {comp_label} sales are a better guide than our estimate here. "
                            "The estimate uses age, distance, mileage and fuel, but not the brand.")
                else:
                    st.caption("The estimate uses age, distance, mileage and fuel. Brand and model are "
                               "used to find these matching sales.")
            else:
                st.caption("Choose a brand and model to compare with sales of the same car.")

    if st.session_state.show_result:
        st.subheader(f"Similar {comp_label} cars that sold" if comp_label else "Similar cars that sold")
        if comps.empty:
            st.write("We have no past sales close to this car. Try a different year or fuel.")
        else:
            car_cards(comps, 3)

with tab_sales:
    f1, f2, f3, f4 = st.columns(4)
    pick_brand = f1.selectbox("Brand", sales["brand"].value_counts().index.tolist(),
                              index=None, placeholder="All brands", key="sales_brand")
    pick_fuel = f2.selectbox("Fuel", FUELS, index=None, placeholder="Any fuel", key="sales_fuel")
    pick_gear = f3.selectbox("Gearbox", ["Manual", "Automatic"], index=None,
                             placeholder="Any gearbox", key="sales_gear")
    top = int(np.ceil(PRICE_CAP))
    budget = f4.slider("Price (₹ lakh)", 0, top, (0, top), key="sales_budget")

    found = sales[sales["selling_price"].between(*budget)]
    for column, choice in [("brand", pick_brand), ("fuel", pick_fuel), ("gearbox", pick_gear)]:
        if choice:
            found = found[found[column] == choice]

    if found.empty:
        st.info("No past sales match these filters. Try a wider price range.")
    else:
        m1, m2, m3 = st.columns(3)
        m1.metric("Cars sold", f"{len(found):,}")
        m2.metric("Middle price", lakh(found["selling_price"].median()))
        m3.metric("Middle distance driven", f"{found['km_driven'].median():,.0f} km")

        by_age = (found.groupby("age")["selling_price"].agg(price="median", cars="size")
                  .reset_index().query("cars >= 10"))
        if len(by_age) >= 3:
            st.subheader("How price changes with age")
            base = alt.Chart(by_age).encode(
                x=alt.X("age:Q", title="Age of car (years)",
                        axis=alt.Axis(tickMinStep=1, format="d", grid=False)),
                y=alt.Y("price:Q", title="Middle price (₹ lakh)", scale=alt.Scale(zero=True)),
                tooltip=[alt.Tooltip("age:Q", title="Age (years)"),
                         alt.Tooltip("price:Q", title="Middle price (₹ lakh)", format=".2f"),
                         alt.Tooltip("cars:Q", title="Cars sold", format=",")])
            st.altair_chart((base.mark_line(color=ACCENT, strokeWidth=2)
                             + base.mark_circle(color=ACCENT, size=70, opacity=1)).properties(height=280),
                            width="stretch")
            st.caption("Ages with fewer than 10 sales are left out.")

        st.subheader("Examples from our records")
        order = st.segmented_control("Sort by", ["Most popular", "Lowest price", "Highest price", "Fewest km"],
                                     default="Most popular", key="sales_sort")
        if order == "Lowest price":
            shown = found.sort_values("selling_price")
        elif order == "Highest price":
            shown = found.sort_values("selling_price", ascending=False)
        elif order == "Fewest km":
            shown = found.sort_values("km_driven")
        else:  # one typical car from each of the best-selling models
            typical = found.assign(
                sold=found.groupby(["make", "family"])["model"].transform("size"),
                off=(found["selling_price"]
                     - found.groupby(["make", "family"])["selling_price"].transform("median")).abs())
            typical = typical.sort_values("off", kind="stable")
            typical["nth"] = typical.groupby(["make", "family"]).cumcount()
            shown = typical.sort_values(["nth", "sold"], ascending=[True, False], kind="stable")
        car_cards(shown.head(9), 3)

        with st.expander(f"See all {len(found):,} sales as a table"):
            st.dataframe(
                shown[["title", "selling_price", "age", "km_driven", "mileage", "fuel", "gearbox"]],
                hide_index=True, width="stretch",
                column_config={
                    "title": "Car",
                    "selling_price": st.column_config.NumberColumn("Price (₹ lakh)", format="%.2f"),
                    "age": "Age (years)",
                    "km_driven": st.column_config.NumberColumn("Distance (km)", format="localized"),
                    "mileage": st.column_config.NumberColumn("Mileage (km per litre)", format="%.1f"),
                    "fuel": "Fuel", "gearbox": "Gearbox"})

st.divider()
st.caption("Prices are estimates from past sales, not an offer to buy. The final price depends on "
           "your car's condition, service history and location. Prices in our records stop at "
           f"₹{PRICE_CAP:.1f} lakh, so cars worth more will show as that amount or more.")
