import streamlit as st 
import pandas as pd
import xgboost as xgb
import datetime as dt 
import numpy as np 
import pickle
import joblib

st.header("PitchPattern")
tab1, tab2, tab3 = st.tabs(["Main Model", "Algorithm Insight", "ML in General"])

with tab1:
    st.title("Football Predictor for season 25/26")

    st.subheader("Trained on Available Historical Data")

    st.write("Fill in the following fields to get the predicted outcome")
    st.write("Enter the Match Combination you want the to predict for")
    st.write("This is a Machine Learning Model that has been made to predict outcomes solely based on historical data")
    st.write("Predicted outcomes will either come as Draw, Home, or Away")
    st.write("The prediction comes in a number to aid in model explanation later")
    st.write("0 = away team wins, 1 = draw, 2 = home team wins")

    bundle = joblib.load("/Users/vardhangaur/ml_streamlit_demo/model_bundle.pkl")
    model = bundle["model"]
    num_cols = bundle["num_cols"]
    cat_cols = bundle["cat_cols"]

    home_club_name = st.selectbox("Pick the home team",
    ["Manchester City Football Club",
    "Chelsea Football Club",
    "Burnley FC",
    "Manchester United Football Club",
    "Association Football Club Bournemouth",
    "Arsenal Football Club",
    "Aston Villa Football Club",
    "Brentford Football Club"
    "Brighton and Hove Albion Football Club",
    "Tottenham Hotspur Football Club",
    "Leeds United",
    "Newcastle United Football Club",
    "West Ham United Football Club",
    "Crystal Palace Football Club",
    "Wolverhampton Wanderers Football Club",
    "Sunderland AFC",
    "Nottingham Forest Football Club",
    "Fulham Football Club",
    "Everton Football Club",
    "Liverpool Football Club"])

    away_club_name = st.selectbox("Pick the away team",
    ["Manchester City Football Club",
    "Chelsea Football Club",
    "Burnley FC",
    "Manchester United Football Club",
    "Association Football Club Bournemouth",
    "Arsenal Football Club",
    "Aston Villa Football Club",
    "Brentford Football Club"
    "Brighton and Hove Albion Football Club",
    "Tottenham Hotspur Football Club",
    "Leeds United",
    "Newcastle United Football Club",
    "West Ham United Football Club",
    "Crystal Palace Football Club",
    "Wolverhampton Wanderers Football Club",
    "Sunderland AFC",
    "Nottingham Forest Football Club",
    "Fulham Football Club",
    "Everton Football Club",
    "Liverpool Football Club"])

    referee = st.text_input("Referee Name")

    club_info = {
        "Manchester City Football Club":"Etihad Stadium",
        "Chelsea Football Club":"Stamford Bridge",
        "Burnley FC":"Turf Moor",
        "Manchester United Football Club":"Old Trafford",
        "Association Football Club Bournemouth":"Vitality Stadium",
        "Arsenal Football Club":"Emirates Stadium",
        "Aston Villa Football Club":"Villa Park",
        "Brentford Football Club":"Gtech Community Stadium",
        "Brighton and Hove Albion Football Club":"AMEX Stadium",
        "Tottenham Hotspur Football Club":"Tottenham Hotspur Stadium",
        "Leeds United":"Elland Road",
        "Newcastle United Football Club":"St James' Park",
        "West Ham United Football Club":"London Stadium",
        "Crystal Palace Football Club":"Selhurst Park",
        "Wolverhampton Wanderers Football Club":"Molineux Stadium",
        "Sunderland AFC":"Stadium of Light",
        "Nottingham Forest Football Club":"The City Ground",
        "Fulham Football Club":"Craven Cottage",
        "Everton Football Club":"Goodison ark",
        "Liverpool Football Club":"Anfield",
    } 

    st.text_input("Enter user prediction here")

    home_club_position = st.number_input("Home Position", 0, 20)
    away_club_position = st.number_input("Away Position", 0, 20)
    week = st.number_input("Matchweek", 0, 36)
    home_squad_size = st.number_input("Squad Size Home",20,25)
    away_squad_size = st.number_input("Squad Size Away",20,25)
    attendance = st.number_input("Attendance",0,15000000)
    suffix = '. Matchday'
    home_club_formation = st.text_input("Enter formation of home in the format of X-Z-Z abcde (eg 4-3-3 Attacking)")
    away_club_formation = st.text_input("Enter formation in away the format of X-Z-Z abcde (eg 4-3-3 Attacking)")
    home_foreigners_number = st.number_input("Home - Foriegners number",0,20)
    away_foreigners_number = st.number_input("Away - Foriegners number",0,20)


    stadium = club_info.get(home_club_name)
    home_average_age = 50
    away_average_age = 24.5
    home_national_team_players = home_squad_size - home_foreigners_number
    away_national_team_players = away_squad_size - away_foreigners_number
    age_difference = home_average_age - away_average_age

    confederation = "europa"
    domestic_league_code = "GB1"
    country_name = "England"
    country_id = 189
    is_major_national_league = True
    home_last_season = 2024 #usual taken
    away_last_season = 2024 #usual taken 
    season = 2025
    round = round = f"{week}. Matchday"
    home_foreigners_percentage = (home_foreigners_number)/(home_squad_size if home_squad_size != 0 else np.nan)
    away_foreigners_percentage = (away_foreigners_number)/(away_squad_size if away_squad_size != 0 else np.nan)
    home_team_chemistry_score = (home_national_team_players)/(home_squad_size if home_squad_size != 0 else np.nan )
    away_team_chemistry_score = (away_national_team_players)/(away_squad_size if away_squad_size != 0 else np.nan )
    chemistry_diff = home_team_chemistry_score - away_team_chemistry_score

    input_data = pd.DataFrame({
        "season":[season],
        "round":[round],
        "home_club_name":[home_club_name],
        "away_club_name":[away_club_name],
        "home_club_position":[home_club_position],
        "away_club_position":[away_club_position],
        "stadium":[stadium],
        "attendance":[attendance],
        "referee":[referee],
        "home_club_formation":[home_club_formation],
        "away_club_formation":[away_club_formation],
        "domestic_league_code":[domestic_league_code],
        "confederation":[confederation],
        "is_major_national_league":[is_major_national_league],
        "country_id":[country_id],
        "country_name":[country_name],
        "home_squad_size":[home_squad_size],
        "away_squad_size":[away_squad_size],
        "home_average_age":[home_average_age],
        "away_average_age":[away_average_age],
        "age_difference":[age_difference],
        "home_foreigners_number":[home_foreigners_number],
        "away_foreigners_number":[away_foreigners_number],
        "home_foreigners_percentage":[home_foreigners_percentage],
        "away_foreigners_percentage":[away_foreigners_percentage],
        "home_national_team_players":[home_national_team_players],
        "away_national_team_players":[away_national_team_players],
        "home_last_season":[home_last_season],
        "away_last_season":[away_last_season],
        "home_team_chemistry_score":[home_team_chemistry_score],
        "away_team_chemistry_score":[away_team_chemistry_score],
        "chemistry_diff":[chemistry_diff],
    })

    for col in cat_cols:
        if col in input_data.columns:
            input_data[col] = input_data[col].astype('category')

    for col in num_cols:
        input_data[col] = pd.to_numeric(input_data[col], errors='coerce')

    if st.button("Predict result from model"):
        prediction = model.predict(input_data)
        st.success(("Predicted Outcome " + str(int(prediction[0]))))

with tab2:
    st.write("In this model, I have made use of a main machine learning Algorithm called Xgboost to predict football outcomes from a large dataset of historical data. Down below, I have tried my best to shed light on the way I went about this creation, what algorithms I used and how they work. To understand more, keep reading.")
    st.header("The data")
    st.write("Below is a snippet of how data looks when one initially begins to understand connections between datapoints in a dataset.")
    st.image("/Users/vardhangaur/ml_streamlit_demo/Screenshot 2026-02-09 at 8.36.39 PM.png")
    st.write("The data comes in the form of a CSV File. In this case, the dataset obtained from Kaggle had 9 CSV files, out of which 4 were selected and merged. The data comes in rows and columns and gives an amazing picture of the features and datapoints from which the model should make predictions, and how these features can be removed or altered to enhance predictions. Extensive data intepreation and data cleaning was done for this model.")

    st.header("The Algorithm")
    st.write("The algorithm that I used for this ML Model is called XGboost (Extreme Gradient Boosting Alogrithm). This model can be used for classification as well as regression, and I used it for classification. It utilizes the concept of decision trees, and in specific, an ensemble of them. This Model works really well with large datasets and uses optimization techniques such as Gradient Descent, Cost Function, and Reguralization. I chose this model because of its easy to use implementation and its Boosting Technqiue. A plus point was that it works well with a large dataset as well.")

    st.subheader("Boosting vs Bagging")
    st.write("Both boosting and bagging algorithms use the concept of decision trees. Bagging algorithms make use of multiple decision trees at once, where in which each decision tree makes a prediction, and the overall average/most frequent prediction(s) is/are chosen. This is why it is called Bagging, where it bags the decisions of the decision trees to come to a final decision.")
    st.write("Boosting algorithms, on the other hand, use a technqiue of minimizing error. Essentially, boosting works sequentially, where each decision tree works on the errors of the previous ones. A weak decision tree is created at first, from which errors are identified in predictions. Then, another decision tree works on fixing the errors of this one by being trained on the errors, and that process continues again and again, reducing error and minimizing the loss function as trees work on and be trained on the errors of the previous ones.")
    st.image("/Users/vardhangaur/ml_streamlit_demo/Boosting vs Bagging.png")
    st.write("Xgboost is a Boosting Algorithm, meaning it uses an ensemble of decision tress sequentially to minimize error in its class predictions")

    st.subheader("Gradient Descent")
    st.write("Gradient Descent is a core concept in Machine Learning. It is an optimization algorithm to minimize the cost function (function of error between predicted and targeted values)")
    st.image("/Users/vardhangaur/ml_streamlit_demo/gradient descent.png")
    st.write("Gradient descent uses the mathematical concept of convergence to essentially find the best parameters for a model to reduce the cost function. It does this by constantly updating thre parameters as it goes down a slope, finding its way to the local minima or the steepest point where in which the error is minimal")
    st.write("Xgboost uses a type of gradient descent in its function, helping it efficeiny and reducing error margins")

with tab3:
    st.write("For complete beginners, Machine learning is an important subset of Artificial Intelligence where in which systems learn and identify patterns from data, making decisions using statistical analysis.")
    st.write("In essence, a machine learns from something, wether it be data, patterns, words, or any thing at all. The machine uses these learnings to make decisions, predictions, etc.") 

    st.header("Machine learning introduction")
    st.video("/Users/vardhangaur/ml_streamlit_demo/What is Machine Learning 1080p.mp4")
    st.write("The video above is an amazing introduction to machine learning in general, some of its common alogrithms, and its mathematical foundations.") 

    st.header("Regression and Classification")
    st.write("Supervised learning is when a system learns from data, where in which the system is given labels to data. The system learns from labeled data to analyse and make decisions.")
    st.write("The 2 most common types of supervised learning are Regression and Classification. Both of these these methods can be implemented through various specific algorithms in the field of machine learning. While there is another type of learning known as unsupervised learning, that concept is more advanced.")
    st.subheader("Regression")
    st.image("/Users/vardhangaur/ml_streamlit_demo/regression pic.png")
    st.write("Regression is used when one needs to predict numbers or numerical outcomes. Regression seeks to find the line of best fit in the data, making sure the predictions are closest to actual values.")
    st.write("Regression can be used to predict house prices, forecast sales of a company, predicting temperatures of a city and much more.")

    st.subheader("Classification")
    st.image("/Users/vardhangaur/ml_streamlit_demo/classification.png")
    st.write("Classification is used when one needs to classify data in groups or categories. Classification seeks to assign data labels based on the data it was trained, essentially classifying data.")
    st.write("Classification can be used to classify diseases, filter emails that are spam, predict match outcomes, etc.")

    st.header("Machine Learning in Real life")
    st.subheader("Content Reccomendations")
    st.image("/Users/vardhangaur/ml_streamlit_demo/youtube ml.jpeg")
    st.write("Youtube content reccomedendations are an excellent example of Machine Learning in daily life. Essentially, a model on the backend is analysing the content the user watches and then suggesting content based on what the user is watching. The model learns from user pickings and thus tailors reccomendations, finding patterns and probabailities of a user watching a certian video.")
    st.subheader("Self Driving Cars")
    st.image("/Users/vardhangaur/ml_streamlit_demo/self driving ml.jpeg")
    st.write("Self driving cars have become the new frontier of innovation in the automobile industry. Their core technology is centric to machine learning. The model that the car uses has essentially been trained on millions of situations, images, videos and much more to make the best possible decision without any human interference. The car uses image detection at a great level, which means its model has been trained to classify obstacles accordingly and operate the car.")


