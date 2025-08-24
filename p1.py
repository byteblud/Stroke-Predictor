# ==================== IMPORTS ====================
import pandas as pd
import numpy as np
import sqlite3
import matplotlib.pyplot as plt
import seaborn as sns
import uuid
import joblib
import warnings
from datetime import datetime
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import (RandomForestClassifier, 
                            GradientBoostingClassifier, 
                            AdaBoostClassifier)
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                           f1_score, roc_auc_score, confusion_matrix,
                           classification_report, ConfusionMatrixDisplay)
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
warnings.filterwarnings('ignore')


DB_NAME = "stroke_prediction_system.db"
MODEL_SAVE_PATH = "best_stroke_model.pkl"
PREPROCESSOR_SAVE_PATH = "stroke_preprocessor.pkl"
RANDOM_STATE = 42
TEST_SIZE = 0.25

def initialize_database():
    """Initialize SQLite database with proper schema"""
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    cursor.execute('''
    CREATE TABLE IF NOT EXISTS patient_history (
        patient_id TEXT PRIMARY KEY,
        name TEXT,
        age REAL,
        gender TEXT,
        hypertension INTEGER,
        heart_disease INTEGER,
        ever_married TEXT,
        work_type TEXT,
        residence_type TEXT,
        avg_glucose_level REAL,
        bmi REAL,
        smoking_status TEXT,
        prediction_result INTEGER,
        prediction_probability REAL,
        prediction_notes TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    ''')
    
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS model_performance (
        model_id INTEGER PRIMARY KEY AUTOINCREMENT,
        model_name TEXT,
        accuracy REAL,
        precision REAL,
        recall REAL,
        f1_score REAL,
        roc_auc REAL,
        training_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    ''')
    
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS feature_importance (
        feature_name TEXT,
        importance_score REAL,
        model_name TEXT,
        recorded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    ''')
    
    conn.commit()
    return conn


def load_and_preprocess_data():
    """Load and preprocess stroke dataset"""
    try:
        df = pd.read_csv("healthcare-dataset-stroke-data.csv")
        df = df.dropna(subset=['gender', 'age', 'hypertension', 'heart_disease'])
        df['bmi'] = df['bmi'].fillna(df['bmi'].median())
        
        categorical_map = {
            'gender': {'Male': 1, 'Female': 0, 'Other': 2},
            'ever_married': {'Yes': 1, 'No': 0},
            'work_type': {'Private': 0, 'Self-employed': 1, 'Govt_job': 2, 
                         'children': 3, 'Never_worked': 4},
            'Residence_type': {'Urban': 1, 'Rural': 0},
            'smoking_status': {'formerly smoked': 1, 'never smoked': 0, 
                              'smokes': 2, 'Unknown': 3}
        }
        
        for col, mapping in categorical_map.items():
            df[col] = df[col].map(mapping)
        
        return df
    
    except Exception as e:
        print(f"Error loading data: {e}")
        return None

def perform_comprehensive_eda(df):
    """Generate 8 detailed EDA visualizations"""
    plt.figure(figsize=(24, 18))
    plt.suptitle("Comprehensive Stroke Dataset Analysis", fontsize=10)
    
    # 1. Stroke Distribution
    plt.subplot(3, 3, 1)
    sns.countplot(x='stroke', data=df)
    plt.title("Target Variable Distribution")
    
    # 2. Age Distribution
    plt.subplot(3, 3, 2)
    sns.histplot(data=df, x='age', hue='stroke', kde=True, bins=30)
    plt.title("Age Distribution by Stroke Status")
    
    # 3. Glucose Levels
    plt.subplot(3, 3, 3)
    sns.boxplot(x='stroke', y='avg_glucose_level', data=df)
    plt.title("Glucose Level Comparison")
    
    # 4. BMI Analysis
    plt.subplot(3, 3, 4)
    sns.scatterplot(x='age', y='bmi', hue='stroke', data=df, alpha=0.6)
    plt.title("Age vs BMI with Stroke Risk")
    
    # 5. Hypertension Impact
    plt.subplot(3, 3, 5)
    sns.countplot(x='hypertension', hue='stroke', data=df)
    plt.title("Hypertension Impact on Stroke Risk")
    
    # 6. Heart Disease Analysis
    plt.subplot(3, 3, 6)
    sns.countplot(x='heart_disease', hue='stroke', data=df)
    plt.title("Heart Disease Impact on Stroke Risk")
    
    # 7. Smoking Status
    plt.subplot(3, 3, 7)
    sns.countplot(x='smoking_status', hue='stroke', data=df)
    plt.title("Smoking Status vs Stroke Risk")
    plt.xticks(rotation=45)
    
    # 8. Work Type Analysis
    plt.subplot(3, 3, 8)
    sns.countplot(x='work_type', hue='stroke', data=df)
    plt.title("Work Type vs Stroke Risk")
    plt.xticks(rotation=45)
    
    plt.tight_layout()
    plt.savefig("comprehensive_stroke_eda.png")
    plt.show()

def train_and_evaluate_models(df, conn):
    """Train multiple models with hyperparameter tuning"""
    X = df.drop(['stroke', 'id'], axis=1, errors='ignore')
    y = df['stroke']
    
    numeric_features = ['age', 'avg_glucose_level', 'bmi']
    categorical_features = ['gender', 'hypertension', 'heart_disease',
                          'ever_married', 'work_type', 'Residence_type',
                          'smoking_status']
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ])
    
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
    
    smote = SMOTE(random_state=RANDOM_STATE)
    X_train_res, y_train_res = smote.fit_resample(preprocessor.fit_transform(X_train), y_train)
    
    models = {
        'Random Forest': RandomForestClassifier(random_state=RANDOM_STATE),
        'XGBoost': XGBClassifier(random_state=RANDOM_STATE, eval_metric='logloss'),
        'LightGBM': LGBMClassifier(random_state=RANDOM_STATE),
        'Gradient Boosting': GradientBoostingClassifier(random_state=RANDOM_STATE)
    }
    
    # Train and evaluate each model
    results = []
    for name, model in models.items():
        print(f"\nTraining {name}...")
        
        model.fit(X_train_res, y_train_res)
        
        X_test_trans = preprocessor.transform(X_test)
        y_pred = model.predict(X_test_trans)
        y_prob = model.predict_proba(X_test_trans)[:, 1]
        
        metrics = {
            'model': name,
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1': f1_score(y_test, y_pred),
            'roc_auc': roc_auc_score(y_test, y_prob),
            'confusion_matrix': confusion_matrix(y_test, y_pred)
        }
        results.append(metrics)
        
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO model_performance 
            (model_name, accuracy, precision, recall, f1_score, roc_auc)
            VALUES (?, ?, ?, ?, ?, ?)
        ''', (name, metrics['accuracy'], metrics['precision'], 
              metrics['recall'], metrics['f1'], metrics['roc_auc']))
        conn.commit()
        
        if hasattr(model, 'feature_importances_'):
            feature_names = (preprocessor.named_transformers_['num'].get_feature_names_out().tolist() + 
                           preprocessor.named_transformers_['cat'].get_feature_names_out().tolist())
            
            for feature, importance in zip(feature_names, model.feature_importances_):
                cursor.execute('''
                    INSERT INTO feature_importance 
                    (feature_name, importance_score, model_name)
                    VALUES (?, ?, ?)
                ''', (feature, importance, name))
            conn.commit()
    
    best_model = max(results, key=lambda x: x['roc_auc'])
    print(f"\nBest Model: {best_model['model']} with ROC AUC: {best_model['roc_auc']:.4f}")
    
    joblib.dump(models[best_model['model']], MODEL_SAVE_PATH)
    joblib.dump(preprocessor, PREPROCESSOR_SAVE_PATH)
    
    return results

def predict_new_patient(conn):
    """Interactive prediction interface"""
    try:
        model = joblib.load(MODEL_SAVE_PATH)
        preprocessor = joblib.load(PREPROCESSOR_SAVE_PATH)
    except:
        print("Please train models first!")
        return
    
    print("\n" + "="*50)
    print("STROKE RISK PREDICTION INTERFACE".center(50))
    print("="*50 + "\n")
    
    while True:
        # Generate unique ID
        patient_id = str(uuid.uuid4())[:8]
        
        print("\nEnter Patient Details:")
        print("--------------------")
        name = input("Full Name: ")
        
        try:
            age = float(input("Age: "))
            gender = input("Gender (Male/Female/Other): ").capitalize()
            hypertension = int(input("Hypertension (1 for Yes, 0 for No): "))
            heart_disease = int(input("Heart Disease (1 for Yes, 0 for No): "))
            ever_married = input("Ever Married (Yes/No): ").capitalize()
            work_type = input("Work Type (Private/Self-employed/Govt_job/children/Never_worked): ")
            residence = input("Residence Type (Urban/Rural): ").capitalize()
            glucose = float(input("Average Glucose Level: "))
            bmi = float(input("BMI: "))
            smoking = input("Smoking Status (formerly smoked/never smoked/smokes/Unknown): ")
            notes = input("Clinical Notes (optional): ")
        except ValueError:
            print("Invalid input! Please try again.")
            continue
        
        input_data = {
            'gender': gender,
            'age': age,
            'hypertension': hypertension,
            'heart_disease': heart_disease,
            'ever_married': ever_married,
            'work_type': work_type,
            'Residence_type': residence,
            'avg_glucose_level': glucose,
            'bmi': bmi,
            'smoking_status': smoking
        }
        
        input_df = pd.DataFrame([input_data])
        
        # Convert categorical variables (same as training)
        categorical_map = {
            'gender': {'Male': 1, 'Female': 0, 'Other': 2},
            'ever_married': {'Yes': 1, 'No': 0},
            'work_type': {'Private': 0, 'Self-employed': 1, 'Govt_job': 2, 
                         'children': 3, 'Never_worked': 4},
            'Residence_type': {'Urban': 1, 'Rural': 0},
            'smoking_status': {'formerly smoked': 1, 'never smoked': 0, 
                              'smokes': 2, 'Unknown': 3}
        }
        
        for col, mapping in categorical_map.items():
            input_df[col] = input_df[col].map(mapping)
        
        X_trans = preprocessor.transform(input_df)
        prediction = model.predict(X_trans)[0]
        probability = model.predict_proba(X_trans)[0][1] * 100  # as percentage
        
        print("\n" + "="*50)
        print("PREDICTION RESULTS".center(50))
        print("="*50)
        print(f"\nPatient: {name}")
        print(f"Stroke Risk: {'HIGH ' if prediction == 1 else 'LOW '}")
        print(f"Probability: {probability:.1f}%")
        print(f"Patient ID: {patient_id}")
        
        # Save to database
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO patient_history 
            (patient_id, name, age, gender, hypertension, heart_disease, 
             ever_married, work_type, residence_type, avg_glucose_level, 
             bmi, smoking_status, prediction_result, prediction_probability,
             prediction_notes)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (patient_id, name, age, gender, hypertension, heart_disease,
              ever_married, work_type, residence, glucose, bmi, smoking,
              prediction, probability, notes))
        conn.commit()
        
        # Continue prediction?
        cont = input("\nPredict for another patient? (y/n): ").lower()
        if cont != 'y':
            break

def main():
    """Main program execution"""
    # Initialize database
    conn = initialize_database()
    
    # Load and preprocess data
    df = load_and_preprocess_data()
    if df is None:
        print("Failed to load data. Exiting...")
        return
    
    perform_comprehensive_eda(df)
    
    model_results = train_and_evaluate_models(df, conn)
    
    predict_new_patient(conn)
    
    conn.close()
    print("\nSystem shutdown completed.")

if __name__ == "__main__":
    print("\n" + "="*60)
    print("STROKE PREDICTION SYSTEM".center(60))
    print("Academic Project - Group [X]".center(60))
    print("="*60 + "\n")
    
    main()
