import pandas as pd
import datetime
import pickle

# data transformation

cars_df = pd.read_csv(r"C:\Users\swath\mlops_scaler\data\cars24-car-price-cleaned-new.csv")

cars_df['age'] = datetime.datetime.now().year - cars_df['year']
cars_df.drop(columns=['year'], inplace=True)
cars_df = pd.get_dummies(cars_df, columns=['fuel'], prefix='', prefix_sep='')
cars_df['average_driven_per_year'] = cars_df['km_driven'] / cars_df['age']

cars_df.to_csv(r"C:\Users\swath\mlops_scaler\data\cars24-car-price-cleaned-new.csv", index=False)