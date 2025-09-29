import streamlit as st
import pickle
import pandas as pd

# Load the trained model
try:
    with open('SVM_tuned_model.pkl', 'rb') as f:
        model = pickle.load(f)
except FileNotFoundError:
    st.error("Model file not found. Please make sure 'SVM_tuned_model.pkl' is in the correct directory.")
    st.stop()

# Define the features based on the training data
# Ensure the order and names of features match the training data
# You might need to adjust this list based on your actual features
features = ['Outlet_Type', 'Location', 'Tea_Premix', 'Shelf_Space', 'Girnar', 'Wagh_Bakri', 'Red_Label', 'Granuel_Beans', 'Other', 'Stock_Availability', 'Return_Policy_Awareness', 'Margin', 'Reason']

st.title('Amul Stocking Intent Prediction')

st.write("Enter the features below to predict Amul Stocking Intent.")

# Create input fields for each feature
input_data = {}
for feature in features:
    input_data[feature] = st.number_input(f'Enter value for {feature}', value=0) # You might need to adjust the default value and type of input based on your features (e.g., st.selectbox for categorical)

# Create a DataFrame from the input data
input_df = pd.DataFrame([input_data])

# Make prediction when the button is clicked
if st.button('Predict'):
    prediction = model.predict(input_df)

    # Assuming the target variable 'Amul_Stocking_Intent' was label encoded
    # You might need to map the predicted label back to the original category
    # For example, if 0 was 'Not Ready' and 1 was 'Ready'
    predicted_intent = "Ready" if prediction[0] == 1 else "Not Ready"

    st.write(f'Predicted Amul Stocking Intent: {predicted_intent}')
