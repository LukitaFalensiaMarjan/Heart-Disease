# Health Risk Assessment System

A modern machine learning-based health risk assessment platform for cardiovascular disease prediction.

## Features

- **Advanced Prediction Model**: Random Forest Classifier optimized for high accuracy
- **Comprehensive Health Input**: 13 clinical health metrics for thorough evaluation
- **Real-time Analysis**: Instant predictions with confidence metrics
- **Modern Dashboard**: Clean, professional interface with intuitive navigation
- **Model Transparency**: Detailed statistics and feature importance visualization
- **Local Processing**: All data processing occurs locally, ensuring privacy

## Quick Start

### Installation

1. Extract the project files
2. Navigate to the project directory
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### Running the Application

In the project directory, run:

```bash
streamlit run app.py
```

The application will open in your default browser at `http://localhost:8501`

## Usage

### Assessment Page

1. Enter patient health metrics in the form
2. Adjust values using sliders and dropdowns
3. Click "Evaluate Health" to get predictions
4. Review the assessment results with confidence levels

### Available Metrics

- Age
- Gender
- Chest Pain Type
- Resting Blood Pressure
- Cholesterol Level
- Fasting Blood Sugar
- Resting ECG
- Maximum Heart Rate
- Exercise-Induced Angina
- ST Depression (oldpeak)
- ST Segment Slope
- Number of Major Vessels
- Thalassemia Type

### System Info Page

- Overview of the system capabilities
- Technology stack information
- Important disclaimers
- Privacy policy

### Model Statistics Page

- Performance metrics (Accuracy, Precision, Recall, F1-Score)
- Model architecture details
- Feature importance analysis

## Model Details

- **Algorithm**: Random Forest Classifier
- **Preprocessing**: Feature Selection, PCA, Standard Scaling
- **Training Dataset**: Heart Disease Dataset (UCI)
- **Accuracy**: 85.2%

## Important Notes

- This tool is for informational purposes only
- Not a substitute for professional medical diagnosis
- Always consult healthcare professionals for medical advice
- Data is processed locally and not stored externally

## File Structure

```
├── app.py                       # Main Streamlit application
├── requirements.txt             # Python dependencies
├── heart_disease.ipynb          # Model training notebook
└── saved_models/
    ├── heart_disease_model.pkl  # Trained classifier
    ├── scaler.pkl               # Data scaler
    ├── feature_selector.pkl     # Feature selector
    └── pca_transformer.pkl      # PCA transformer
```

## Technical Stack

- **Framework**: Streamlit
- **ML Library**: Scikit-learn
- **Data Processing**: Pandas, NumPy
- **Visualization**: Plotly
- **Language**: Python 3.8+

## License

This project is provided as-is for educational purposes.
