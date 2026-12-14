import pandas as pd
import numpy as np
import xgboost as xgb
import joblib
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from xgboost import XGBClassifier

clubs = pd.read_csv("/Users/vardhangaur/ml_streamlit_demo/datasets/clubs.csv")
competitions = pd.read_csv("/Users/vardhangaur/ml_streamlit_demo/datasets/competitions.csv")
games = pd.read_csv("/Users/vardhangaur/ml_streamlit_demo/datasets/games.csv")
appearances = pd.read_csv("/Users/vardhangaur/ml_streamlit_demo/datasets/appearances.csv")

# renaming for a lower string - self 
games = games.rename(columns=str.lower)
clubs = clubs.rename(columns=str.lower)
competitions = competitions.rename(columns=str.lower)
appearances = appearances.rename(columns=str.lower)

games = games[games["competition_id"]=="GB1"]
games = games.drop(columns=['url'])
competitions = competitions[competitions["competition_id"]=="GB1"]
clubs = clubs[clubs["domestic_competition_id"]=="GB1"]
clubs = clubs.drop(columns=['club_code','name','total_market_value','stadium_name','stadium_seats','net_transfer_record','coach_name','filename','url'])
games_new = games.merge(competitions,on="competition_id",how="left")
games_new = games_new.drop(columns=['url'])

games_new = games_new.merge(clubs.add_prefix('home_'), left_on='home_club_id', right_on='home_club_id', how='left')
games_new = games_new.merge(clubs.add_prefix('away_'), left_on='away_club_id', right_on='away_club_id', how='left')
games_new = games_new.drop(columns=['home_home_club_id', 'away_away_club_id'], errors='ignore')

#chemistry feature engineering - 
games_new['home_team_chemistry_score']=games_new['home_national_team_players']/games_new['home_squad_size'].replace(0, np.nan)
games_new['away_team_chemistry_score']=games_new['away_national_team_players']/games_new['away_squad_size'].replace(0, np.nan)
games_new['chemistry_diff']=games_new['home_team_chemistry_score']-games_new['away_team_chemistry_score'] 

#age difference feature engineering 
games_new['age_difference']= games_new['home_average_age']-games_new['away_average_age'].replace(0, np.nan)

games_new["winner"] = np.where(games_new["home_club_goals"] > games_new["away_club_goals"], "home",
                            np.where(games_new["home_club_goals"] < games_new["away_club_goals"], "away", "draw"))

games_new = games_new.drop(columns=['game_id','home_club_id','away_club_id','date','competition_id','home_domestic_competition_id','away_domestic_competition_id','sub_type','home_club_manager_name','away_club_manager_name','name','type','competition_type','competition_code'], errors='ignore')

X = games_new.drop(columns=['home_club_goals','away_club_goals','aggregate','winner'], errors='ignore')
y = games_new['winner']

le = LabelEncoder()
y_encoded = le.fit_transform(y) 

#Creating pipeline
#defining categorical columns

cat_cols = [c for c in X.columns if X[c].dtype.name in ('object', 'category')]


for col in X.select_dtypes(include='object').columns :
    X[col] = X[col].astype('category')



num_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()

categorical_pipeline = Pipeline(steps=[
    ('encoder',OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(transformers=[
    ('cat', categorical_pipeline, cat_cols),
    ('num', 'passthrough', num_cols)
])

model_pipeline = Pipeline(steps=[
    ('preprocessor',preprocessor),
    ('classifer',XGBClassifier(
    num_class=len(le.classes_), 
    eval_metric='mlogloss',
    max_depth=40,
    learning_rate=0.3,
    n_estimators=50,
    random_state=42,))
])

model_pipeline.fit(X,y_encoded)

joblib.dump({
    "model": model_pipeline,
    "num_cols": num_cols,
    "cat_cols": cat_cols
}, "model_bundle.pkl")



#best learning rate is 0.3,0.4
#best max depth is set to 40
#boosting iterations is 40 or n-estimators

