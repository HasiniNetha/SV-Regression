
import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVR
from sklearn.metrics import r2_score, mean_squared_error

st.title("Support Vector Regression Project")

df = pd.read_csv("Social_Network_Ads.csv")

st.subheader("Dataset")
st.dataframe(df.head())

st.subheader("Step 1 : Data Cleaning")

st.write(df.isnull().sum())

df = df.drop_duplicates()

st.write(df.shape)

st.subheader("Step 2 : Data Preprocessing")

encoder = LabelEncoder()

df['Gender'] = encoder.fit_transform(df['Gender'])

X = df[['Gender', 'Age', 'EstimatedSalary']]

y = df['Purchased']

st.subheader("Step 3 : Train Test Split")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

st.subheader("Step 4 : Feature Scaling")

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

st.subheader("Step 5 : Train SVR Model")

model = SVR(kernel='rbf')

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

st.subheader("Step 6 : Model Evaluation")

r2 = r2_score(y_test, y_pred)

rmse = np.sqrt(mean_squared_error(y_test, y_pred))

st.write("R2 Score :", r2)

st.write("RMSE :", rmse)

st.success("SV Regression Project Executed Successfully")
