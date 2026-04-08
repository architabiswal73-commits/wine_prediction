from flask import Flask, render_template, request, jsonify, send_file
import pandas as pd
import numpy as np
import joblib
import torch
import torch.nn as nn
from io import StringIO
import json

app = Flask(__name__, static_folder='static')

# Load models and preprocessors
xgb_model = joblib.load('wine_quality_model.pkl')
scaler = joblib.load('scaler.pkl')
le = joblib.load('label_encoder.pkl')

# Load additional models
taste_model = joblib.load('taste_model.pkl')
taste_encoder = joblib.load('taste_encoder.pkl')
alcohol_label_model = joblib.load('alcohol_label_model.pkl')
alcohol_label_encoder = joblib.load('alcohol_label_encoder.pkl')
flavor_model = joblib.load('flavor_model.pkl')
flavor_encoder = joblib.load('flavor_encoder.pkl')
age_model = joblib.load('age_model.pkl')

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

# Feature names
features = ['fixed acidity', 'volatile acidity', 'citric acid', 'residual sugar', 'chlorides',
            'free sulfur dioxide', 'total sulfur dioxide', 'density', 'pH', 'sulphates', 'alcohol']

import matplotlib.pyplot as plt
import seaborn as sns
import os

# Ensure static directory exists
if not os.path.exists('static'):
    os.makedirs('static')

# Load dataset for analytics
df = pd.read_csv('winequality-red.csv')

# Generate graphs
def generate_bar_graph():
    plt.figure(figsize=(8,6))
    quality_counts = df['quality'].value_counts().sort_index()
    quality_counts.plot(kind='bar', color='skyblue')
    plt.title('Quality Distribution (Bar Graph)')
    plt.xlabel('Quality')
    plt.ylabel('Count')
    plt.savefig('static/bar_graph.png')
    plt.close()
    return 'static/bar_graph.png'

def generate_line_graph():
    plt.figure(figsize=(8,6))
    plt.plot(df['alcohol'], df['quality'], 'o-', alpha=0.5)
    plt.title('Alcohol vs Quality (Line Graph)')
    plt.xlabel('Alcohol (%)')
    plt.ylabel('Quality')
    plt.savefig('static/line_graph.png')
    plt.close()
    return 'static/line_graph.png'

def generate_heatmap():
    plt.figure(figsize=(10,8))
    corr = df.corr()
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f')
    plt.title('Correlation Heatmap')
    plt.savefig('static/heatmap.png')
    plt.close()
    return 'static/heatmap.png'

def generate_pie_chart():
    plt.figure(figsize=(8,6))
    quality_counts = df['quality'].value_counts().sort_index()
    plt.pie(quality_counts.values, labels=quality_counts.index, autopct='%1.1f%%', startangle=140)
    plt.title('Quality Distribution (Pie Chart)')
    plt.axis('equal')
    plt.savefig('static/pie_chart.png')
    plt.close()
    return 'static/pie_chart.png'

# Generate graphs on startup
generate_bar_graph()
generate_line_graph()
generate_heatmap()
generate_pie_chart()

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    wine_name = data.get('wine_name', 'Unknown Wine')
    
    # Extract input values
    X_input = np.array([[
        data['fixed_acidity'],
        data['volatile_acidity'],
        data['citric_acid'],
        data['residual_sugar'],
        data['chlorides'],
        data['free_sulfur_dioxide'],
        data['total_sulfur_dioxide'],
        data['density'],
        data['ph'],
        data['sulphates'],
        data['alcohol']
    ]])
    
    X_scaled = scaler.transform(X_input)
    
    # Make predictions
    quality_pred = int(le.inverse_transform([xgb_model.predict(X_scaled)[0]])[0])
    taste_pred = taste_encoder.inverse_transform([taste_model.predict(X_scaled)[0]])[0]
    alcohol_label_pred = alcohol_label_encoder.inverse_transform([alcohol_label_model.predict(X_scaled)[0]])[0]
    flavor_pred = flavor_encoder.inverse_transform([flavor_model.predict(X_scaled)[0]])[0]
    age_pred = int(age_model.predict(X_scaled)[0])
    
    return jsonify({
        'wine_name': wine_name,
        'quality': quality_pred,
        'taste': taste_pred,
        'alcohol_label': alcohol_label_pred,
        'flavor': flavor_pred,
        'age': age_pred
    })

@app.route('/batch-predict', methods=['POST'])
def batch_predict():
    file = request.files['file']
    df_input = pd.read_csv(file)
    
    X = df_input[features]
    X_scaled = scaler.transform(X)
    
    # Make predictions
    quality_preds = le.inverse_transform(xgb_model.predict(X_scaled))
    taste_preds = taste_encoder.inverse_transform(taste_model.predict(X_scaled))
    alcohol_label_preds = alcohol_label_encoder.inverse_transform(alcohol_label_model.predict(X_scaled))
    flavor_preds = flavor_encoder.inverse_transform(flavor_model.predict(X_scaled))
    age_preds = age_model.predict(X_scaled).astype(int)
    
    results = pd.DataFrame({
        'Quality': quality_preds,
        'Taste': taste_preds,
        'Alcohol Label': alcohol_label_preds,
        'Flavor': flavor_preds,
        'Age': age_preds
    })
    
    # Save to CSV
    csv_filename = 'predictions.csv'
    results.to_csv(csv_filename, index=False)
    
    # Generate batch graphs
    batch_bar_graph = generate_batch_bar_graph(results)
    batch_pie_chart = generate_batch_pie_chart(results)
    batch_scatter_plot = generate_batch_scatter_plot(df_input, results)
    
    return jsonify({
        'csv_download': f'/download/{csv_filename}',
        'graphs': {
            'bar_graph': batch_bar_graph,
            'pie_chart': batch_pie_chart,
            'scatter_plot': batch_scatter_plot
        },
        'summaries': {
            'bar_graph': f'Batch prediction quality distribution: Most common quality is {results["Quality"].mode().iloc[0]} with {results["Quality"].value_counts().max()} samples.',
            'pie_chart': f'Quality proportions in batch: {results["Quality"].value_counts().to_dict()}',
            'scatter_plot': f'Scatter plot shows relationship between input alcohol and predicted quality. Average predicted quality: {results["Quality"].mean():.2f}'
        },
        'stats': {
            'total_samples': len(results),
            'quality_range': f'{results["Quality"].min()}-{results["Quality"].max()}',
            'most_common_quality': int(results['Quality'].mode().iloc[0]),
            'average_age': float(results['Age'].mean())
        }
    })

def generate_batch_bar_graph(results):
    plt.figure(figsize=(8,6))
    quality_counts = results['Quality'].value_counts().sort_index()
    quality_counts.plot(kind='bar', color='lightcoral')
    plt.title('Batch Prediction Quality Distribution (Bar Graph)')
    plt.xlabel('Predicted Quality')
    plt.ylabel('Count')
    plt.savefig('static/batch_bar_graph.png')
    plt.close()
    return 'static/batch_bar_graph.png'

def generate_batch_pie_chart(results):
    plt.figure(figsize=(8,6))
    quality_counts = results['Quality'].value_counts().sort_index()
    plt.pie(quality_counts.values, labels=quality_counts.index, autopct='%1.1f%%', startangle=140)
    plt.title('Batch Prediction Quality Distribution (Pie Chart)')
    plt.axis('equal')
    plt.savefig('static/batch_pie_chart.png')
    plt.close()
    return 'static/batch_pie_chart.png'

def generate_batch_scatter_plot(df_input, results):
    plt.figure(figsize=(8,6))
    plt.scatter(df_input['alcohol'], results['Quality'], alpha=0.6, color='purple')
    plt.title('Input Alcohol vs Predicted Quality (Scatter Plot)')
    plt.xlabel('Alcohol (%)')
    plt.ylabel('Predicted Quality')
    plt.savefig('static/batch_scatter_plot.png')
    plt.close()
    return 'static/batch_scatter_plot.png'

@app.route('/analytics')
def analytics():
    stats = {
        'total_samples': len(df),
        'features': df.shape[1] - 1,
        'quality_range': f"{df['quality'].min()}-{df['quality'].max()}",
        'quality_distribution': df['quality'].value_counts().sort_index().to_dict(),
        'feature_stats': df[features].describe().to_dict(),
        'correlations': df[features + ['quality']].corr()['quality'].drop('quality').to_dict(),
        'graphs': {
            'bar_graph': 'static/bar_graph.png',
            'line_graph': 'static/line_graph.png',
            'heatmap': 'static/heatmap.png',
            'pie_chart': 'static/pie_chart.png'
        },
        'summaries': {
            'bar_graph': 'This bar graph shows the distribution of wine quality ratings. Quality 5 and 6 are the most common, indicating most wines are of average quality.',
            'line_graph': 'The line graph plots alcohol content against quality. Higher quality wines tend to have higher alcohol content, though there is significant variation.',
            'heatmap': 'The correlation heatmap displays relationships between features. Alcohol has the strongest positive correlation with quality, while volatile acidity has the strongest negative correlation.',
            'pie_chart': 'The pie chart represents the proportion of each quality rating. Quality 5 (42.4%) and 6 (39.9%) dominate the dataset.'
        }
    }
    return jsonify(stats)

@app.route('/download/<filename>')
def download_file(filename):
    return send_file(filename, as_attachment=True)

if __name__ == '__main__':
    app.run(debug=True, port=5000)
