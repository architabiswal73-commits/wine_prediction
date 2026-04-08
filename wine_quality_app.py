import streamlit as st
import pandas as pd
import numpy as np
import joblib
import torch
import torch.nn as nn
import plotly.express as px
import plotly.graph_objects as go

# Load models and preprocessors
@st.cache_resource
def load_models():
    try:
        xgb_model = joblib.load('xgboost_tuned_model.pkl')
        lr_model = joblib.load('logistic_regression_tuned_model.pkl')
        nb_model = joblib.load('naive_bayes_tuned_model.pkl')
        scaler = joblib.load('scaler.pkl')
        le = joblib.load('label_encoder.pkl')
        
        # Load deep learning model
        class WineClassifier(nn.Module):
            def __init__(self, input_size, num_classes):
                super(WineClassifier, self).__init__()
                self.fc1 = nn.Linear(input_size, 64)
                self.fc2 = nn.Linear(64, 32)
                self.fc3 = nn.Linear(32, num_classes)
                self.dropout = nn.Dropout(0.2)
            
            def forward(self, x):
                x = torch.relu(self.fc1(x))
                x = self.dropout(x)
                x = torch.relu(self.fc2(x))
                x = self.dropout(x)
                x = self.fc3(x)
                return x
        
        dl_model = WineClassifier(11, 6)
        dl_model.load_state_dict(torch.load('deep_learning_model.pth'))
        dl_model.eval()
        
        return xgb_model, lr_model, nb_model, dl_model, scaler, le
    except Exception as e:
        st.error(f"Error loading models: {e}")
        return None, None, None, None, None, None

# Feature names
features = ['fixed acidity', 'volatile acidity', 'citric acid', 'residual sugar', 'chlorides',
            'free sulfur dioxide', 'total sulfur dioxide', 'density', 'pH', 'sulphates', 'alcohol']

# Page configuration
st.set_page_config(page_title="Wine Quality Predictor", layout="wide", initial_sidebar_state="expanded")
st.title("🍷 Wine Quality Prediction App")
st.markdown("---")

# Load models
xgb_model, lr_model, nb_model, dl_model, scaler, le = load_models()

if None in (xgb_model, lr_model, nb_model, scaler, le):
    st.error("Failed to load models. Ensure all .pkl and .pth files are present.")
else:
    # Sidebar
    st.sidebar.header("Navigation")
    page = st.sidebar.radio("Select Page", ["Single Prediction", "Batch Prediction", "Model Comparison", "Analytics"])
    
    # Page 1: Single Prediction
    if page == "Single Prediction":
        st.header("Single Wine Quality Prediction")
        st.write("Enter wine characteristics to predict quality.")
        
        col1, col2, col3, col4, col5, col6 = st.columns(6)
        with col1:
            fixed_acidity = st.number_input("Fixed Acidity", 4.6, 15.9, 7.4)
        with col2:
            volatile_acidity = st.number_input("Volatile Acidity", 0.12, 1.58, 0.52)
        with col3:
            citric_acid = st.number_input("Citric Acid", 0.0, 1.0, 0.27)
        with col4:
            residual_sugar = st.number_input("Residual Sugar", 0.9, 8.3, 2.5)
        with col5:
            chlorides = st.number_input("Chlorides", 0.01, 0.61, 0.08)
        with col6:
            free_sulfur_dioxide = st.number_input("Free SO2", 1.0, 72.0, 15.0)
        
        col7, col8, col9, col10, col11 = st.columns(5)
        with col7:
            total_sulfur_dioxide = st.number_input("Total SO2", 6.0, 289.0, 46.0)
        with col8:
            density = st.number_input("Density", 0.990, 1.004, 0.997)
        with col9:
            ph = st.number_input("pH", 2.74, 4.01, 3.31)
        with col10:
            sulphates = st.number_input("Sulphates", 0.33, 2.0, 0.66)
        with col11:
            alcohol = st.number_input("Alcohol", 8.4, 14.9, 10.4)
        
        if st.button("🔮 Predict Quality", key="single_predict"):
            X_input = np.array([[fixed_acidity, volatile_acidity, citric_acid, residual_sugar, chlorides,
                                  free_sulfur_dioxide, total_sulfur_dioxide, density, ph, sulphates, alcohol]])
            X_scaled = scaler.transform(X_input)
            
            # Predictions
            xgb_pred = le.inverse_transform([xgb_model.predict(X_scaled)[0]])[0]
            lr_pred = le.inverse_transform([lr_model.predict(X_scaled)[0]])[0]
            nb_pred = le.inverse_transform([nb_model.predict(X_input)[0]])[0]
            
            # Deep learning prediction
            X_tensor = torch.tensor(X_scaled, dtype=torch.float32)
            with torch.no_grad():
                dl_output = dl_model(X_tensor)
                dl_pred = le.inverse_transform([torch.argmax(dl_output, 1).item()])[0]
            
            # Display predictions
            st.subheader("Predictions:")
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("XGBoost", xgb_pred)
            with col2:
                st.metric("Logistic Regression", lr_pred)
            with col3:
                st.metric("Naive Bayes", nb_pred)
            with col4:
                st.metric("Deep Learning", dl_pred)
            
            # Consensus prediction
            predictions = [xgb_pred, lr_pred, nb_pred, dl_pred]
            consensus = max(set(predictions), key=predictions.count)
            st.success(f"🎯 Consensus Quality: **{consensus}**")
    
    # Page 2: Batch Prediction
    elif page == "Batch Prediction":
        st.header("Batch CSV Prediction")
        st.write("Upload a CSV file with wine characteristics to predict quality for multiple samples.")
        
        uploaded_file = st.file_uploader("Upload CSV", type="csv")
        if uploaded_file:
            df = pd.read_csv(uploaded_file)
            st.write("Sample Data:", df.head())
            
            if st.button("🔮 Predict Batch"):
                X = df[features]
                X_scaled = scaler.transform(X)
                
                # Make predictions
                xgb_preds = le.inverse_transform(xgb_model.predict(X_scaled))
                lr_preds = le.inverse_transform(lr_model.predict(X_scaled))
                nb_preds = le.inverse_transform(nb_model.predict(X))
                
                # Deep learning predictions
                X_tensor = torch.tensor(X_scaled, dtype=torch.float32)
                with torch.no_grad():
                    dl_output = dl_model(X_tensor)
                    dl_preds = le.inverse_transform(torch.argmax(dl_output, 1).numpy())
                
                results = pd.DataFrame({
                    'XGBoost': xgb_preds,
                    'Logistic Regression': lr_preds,
                    'Naive Bayes': nb_preds,
                    'Deep Learning': dl_preds
                })
                
                st.write("Predictions:", results)
                
                # Download button
                csv = results.to_csv(index=False)
                st.download_button("Download Predictions", csv, "predictions.csv", "text/csv")
    
    # Page 3: Model Comparison
    elif page == "Model Comparison":
        st.header("Model Performance Comparison")
        
        # Performance metrics
        metrics_data = {
            'Model': ['XGBoost', 'Logistic Regression', 'Naive Bayes', 'Deep Learning'],
            'Test Accuracy': [0.5846, 0.5699, 0.5331, 0.5478],
            'CV Accuracy': [0.5888, 0.5943, 0.5382, 0.55]  # Approximate for DL
        }
        
        metrics_df = pd.DataFrame(metrics_data)
        
        # Bar chart
        fig = go.Figure(data=[
            go.Bar(x=metrics_df['Model'], y=metrics_df['Test Accuracy'], name='Test Accuracy', marker_color='lightblue'),
            go.Bar(x=metrics_df['Model'], y=metrics_df['CV Accuracy'], name='CV Accuracy', marker_color='skyblue')
        ])
        fig.update_layout(title="Model Performance Comparison", barmode='group', yaxis_title="Accuracy")
        st.plotly_chart(fig, use_container_width=True)
        
        # Detailed metrics table
        st.subheader("Model Details:")
        st.table(pd.DataFrame({
            'Model': ['XGBoost', 'Logistic Regression', 'Naive Bayes', 'Deep Learning'],
            'Algorithm': ['Gradient Boosting', 'Linear Classification', 'Probabilistic', 'Neural Network'],
            'Test Accuracy': ['58.46%', '56.99%', '53.31%', '54.78%'],
            'Best For': ['Overall performance', 'Interpretability', 'Fast inference', 'Complex patterns']
        }))
    
    # Page 4: Analytics
    elif page == "Analytics":
        st.header("Dataset Analytics")
        
        # Load dataset
        df = pd.read_csv('winequality-red.csv')
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Samples", len(df))
        with col2:
            st.metric("Features", df.shape[1] - 1)
        with col3:
            st.metric("Quality Range", f"{df['quality'].min()}-{df['quality'].max()}")
        
        st.markdown("---")
        
        # Quality distribution
        fig1 = px.bar(df['quality'].value_counts().sort_index(), title="Wine Quality Distribution", labels={'index': 'Quality', 'value': 'Count'})
        st.plotly_chart(fig1, use_container_width=True)
        
        # Feature statistics
        st.subheader("Feature Statistics")
        st.dataframe(df[features].describe())
        
        # Correlation heatmap
        st.subheader("Feature Correlations with Quality")
        corr_with_quality = df[features + ['quality']].corr()['quality'].drop('quality').sort_values(ascending=False)
        fig2 = px.bar(corr_with_quality, title="Correlation with Quality", labels={'index': 'Feature', 'value': 'Correlation'})
        st.plotly_chart(fig2, use_container_width=True)

st.markdown("---")
st.caption("🍷 Wine Quality Prediction Platform | Built with Streamlit & Machine Learning")
