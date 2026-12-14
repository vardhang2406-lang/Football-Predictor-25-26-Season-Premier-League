# Football-Predictor-25-26-Season-Premier-League

## Project Overview

This project is a machine learning-based football match predictor designed to predict the outcomes of English Premier League matches using historical football data. The model approaches match outcome prediction as a multiclass classification problem, categorising each match into one of three possible outcomes: win, loss, or draw.

Developed as part of my official IB Middle Years Programme (MYP) Personal Project, this project combines my interests in football, machine learning, and statistical data analysis.

The project received a grade of 7/7, the highest achievable grade in the MYP Personal Project.

## Technical Implementation

The prediction system utilises an XGBoost classification model alongside a custom data preprocessing pipeline that transforms historical football data into a structured format suitable for machine learning. The trained model is integrated into a locally deployed Streamlit application, providing an interactive interface through which users can generate match outcome predictions.

**Dataset** - The dataset used for this project is **Football Data from Transfermarkt**, available on Kaggle. Historical football data from this dataset was processed and utilised to train the machine learning model for Premier League match outcome prediction.

## Key Features

- Historical Premier League match data analysis.
- Custom data preprocessing pipeline.
- XGBoost-based multiclass classification.
- Prediction of three possible match outcomes: win, loss, or draw.
- Interactive user interface developed using Streamlit.
- Local deployment of the machine learning application.

## Repository Contents

The files included in this repository are:

**main_model** : Contains the custom data preprocessing pipeline and the implementation of the XGBoost classification model. 
**main_app** : Contains the implementation of the interactive user interface and the integration of the trained machine learning model into a locally deployed application done using Streamlit. 
