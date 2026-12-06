# AgriSense – Crop Recommendation System

AgriSense is a machine-learning-based web application that recommends a suitable crop based on soil nutrient values and environmental conditions. The application uses a trained classification model and provides a simple interface built with Streamlit.

## Features

- Predicts a suitable crop from soil and weather-related inputs.
- Accepts seven input parameters: Nitrogen, Phosphorus, Potassium, temperature, humidity, soil pH, and rainfall.
- Displays the recommended crop.
- Shows prediction confidence when the trained model supports probability predictions.
- Includes Dashboard, Crop Prediction, and About Project sections.
- Uses a green, agriculture-inspired interface.

## Technology Stack

- **Python** – application logic
- **Streamlit** – web interface
- **Pandas** – input data handling
- **Scikit-learn** – machine-learning model
- **Joblib** – loading the saved model

## Project Structure

```text
AgriSense/
│
├── app.py                 # Streamlit application
├── crop_model.pkl         # Trained machine-learning model
├── README.md              # Project documentation
└── requirements.txt       # Python dependencies (optional)
```

## Input Parameters

| Parameter | Description | Unit |
|---|---|---|
| N | Nitrogen content in the soil | kg/ha |
| P | Phosphorus content in the soil | kg/ha |
| K | Potassium content in the soil | kg/ha |
| Temperature | Average temperature | °C |
| Humidity | Relative humidity | % |
| pH | Soil acidity or alkalinity | pH scale |
| Rainfall | Rainfall amount | mm |

## Installation and Setup

### 1. Clone or download the project

Download the project files and open the project folder in VS Code or a terminal.

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 3. Install dependencies

```bash
python -m pip install streamlit pandas scikit-learn joblib
```

If a `requirements.txt` file is available, you can install the dependencies with:

```bash
python -m pip install -r requirements.txt
```

### 4. Check the model file

Make sure `crop_model.pkl` is in the same folder as `app.py`. The application needs this trained model to make predictions.

### 5. Run the application

From the project directory, run:

```bash
python -m streamlit run app.py
```

Streamlit will display a local URL in the terminal. Open that URL in your browser.

## How to Use

1. Open the AgriSense application.
2. Go to **Crop Prediction**.
3. Enter the soil nutrient values and environmental conditions.
4. Click the prediction button.
5. View the recommended crop and, if available, its prediction confidence.

## Model Information

The application loads the trained model from `crop_model.pkl` using Joblib. The model is expected to accept the following features:

```text
N, P, K, temperature, humidity, ph, rainfall
```

The application uses the feature order stored with the model when available. Otherwise, it uses the expected feature list above.

For reliable results, use the same compatible Scikit-learn version that was used to train and save the model. If you encounter a model-version warning or loading error, install the training version or retrain and save the model using your current environment.

## Dataset

The project is based on the Crop Recommendation dataset associated with the Harvestify project. The dataset contains soil nutrient and environmental measurements mapped to crop labels.

Dataset source:

- [Harvestify – Crop Recommendation Dataset](https://github.com/Gladiator07/Harvestify)

Check the repository for the current dataset location and usage terms.

## Important Note

AgriSense provides a machine-learning-based recommendation, not a guarantee of crop yield or agricultural success. Actual crop suitability also depends on local soil conditions, seed quality, irrigation, pests, farming practices, and expert agricultural advice.

## Future Improvements

- Add location-based weather information.
- Include soil testing and location-specific recommendations.
- Display crop details, growing duration, and cultivation guidance.
- Compare multiple suitable crops.
- Improve the model using additional and region-specific data.
- Deploy the application online.

## Author

**Rahul Mishra**

---

*AgriSense – Smart Crop Recommendation using Machine Learning.*
