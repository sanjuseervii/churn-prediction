import numpy as np 
import pandas as pd 
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.feature_selection import SelectKBest, chi2
import xgboost as xgb
from sklearn.metrics import roc_curve, auc
# Load the dataset
df = pd.read_csv('cleaned_telco_churn_data.csv')

#Separate features and target variable
X = df.drop('Churn', axis=1)  # Features
y = df['Churn']  # Target variable
# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# Initialize the Random Forest Classifier
rf_model = RandomForestClassifier(
    n_estimators=200,          
    max_depth=10,              
    min_samples_leaf=4,        
    class_weight='balanced',   
    random_state=42
)

# 2. model training 
rf_model.fit(X_train, y_train)
y_pred = rf_model.predict(X_test)

# 4. Report of model 
print(" MODEL REPORT:\n")
print(classification_report(y_test, y_pred))
#for good accuracy we can find relationship with features 
corr_matrix = df.corr()

# Plot ka size set karte hain
plt.figure(figsize=(16, 12))

# # Heatmap banate hain
sns.heatmap(corr_matrix, annot=False, cmap='coolwarm', linewidths=0.5)

plt.title('Feature Correlation Heatmap', fontsize=16, fontweight='bold')
plt.show()

# print highly correlated model 
highly_correlated = corr_matrix.unstack().sort_values(ascending=False)
print("High Correlation Pairs (> 0.75):\n", highly_correlated[(highly_correlated > 0.75) & (highly_correlated < 1.0)].drop_duplicates())
#drop total charges for better acurracy

X_train_clean = X_train.drop('TotalCharges', axis=1)
X_test_clean = X_test.drop('TotalCharges', axis=1)

# training the fresh tuned model 
rf_model.fit(X_train_clean, y_train)

# new predictions 
y_pred_clean = rf_model.predict(X_test_clean)

# final report 
print("🚀 REPORT AFTER DROPPING TOTALCHARGES (NO MULTICOLLINEARITY):\n")
print(classification_report(y_test, y_pred_clean))
#chi square on each feature to find more relation ships 
chi2_selector = SelectKBest(score_func=chi2, k='all')
chi2_selector.fit(X_train_clean, y_train)
chi2_scores = pd.DataFrame({
    'Feature': X_train_clean.columns,
    'Chi2_Score': chi2_selector.scores_
}).sort_values(by='Chi2_Score', ascending=False)
print("📊 CHI-SQUARE FEATURE SCORES:")
print(chi2_scores)
columns_to_drop = [
    'TotalCharges',                       # High Multicollinearity with tenure
    'gender', 'PhoneService',             # Near Zero Chi-Square score
    'MultipleLines_No phone service',     # Useless low score
    'OnlineSecurity_No internet service',  # Duplicate clone columns
    'DeviceProtection_No internet service',
    'TechSupport_No internet service',
    'StreamingMovies_No internet service',
    'StreamingTV_No internet service',
    'OnlineBackup_No internet service'
]
X_train_final = X_train.drop(columns=columns_to_drop)
X_test_final = X_test.drop(columns=columns_to_drop)
print(f"📉 Pehle features standard the, ab sirf {X_train_final.shape[1]} ultra-focused features bache hain!")
final_rf_model = RandomForestClassifier(
    n_estimators=200,          
    max_depth=10,              
    min_samples_leaf=4,        
    class_weight='balanced',   
    random_state=42
)

final_rf_model.fit(X_train_final, y_train)

# prediction 
y_pred_final = final_rf_model.predict(X_test_final)

#check classification report 
print("\n🏆 FINAL CLEANED MODEL CLASSIFICATION REPORT:\n")
print(classification_report(y_test, y_pred_final))
#xg boost algorithm
# Step 1: calculate the class imbalance
# Formula: (Total Class 0 log) / (Total Class 1 log)
ratio = float(y_train.value_counts()[0]) / y_train.value_counts()[1]
print(f"⚖️ XGBoost Imbalance Weight: {ratio:.2f}")

# Step 2: XGBoost Model Setup
xgb_model = xgb.XGBClassifier(
    n_estimators=200,            
    max_depth=5,               
    learning_rate=0.05,          
    scale_pos_weight=ratio,      
    random_state=42,
    eval_metric='logloss'       
)

# Step 3: trainiing on clean data 
xgb_model.fit(X_train_final, y_train)

# Step 4: Predictions 
y_pred_xgb = xgb_model.predict(X_test_final)

# Step 5: The Final Showdown Report!
print("\n🚀 XGBOOST MODEL CLASSIFICATION REPORT:\n")
print(classification_report(y_test, y_pred_xgb))
#rac-aug
y_prob_xgb = xgb_model.predict_proba(X_test_final)[:, 1]

# Step 1: FPR, TPR  and diffrent threshhold calculations 
fpr, tpr, thresholds = roc_curve(y_test, y_prob_xgb)

# AUC score 
roc_auc = auc(fpr, tpr)

# Step 3: Optimal Threshold  (Youden's J statistic)
# point where tpr is high and fpr is low 
optimal_idx = np.argmax(tpr - fpr)
optimal_threshold = thresholds[optimal_idx]

# Step 4: ROC Curve Plotting 
plt.figure(figsize=(10, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC Curve (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Guess (0.5)')
plt.scatter(fpr[optimal_idx], tpr[optimal_idx], color='red', s=100, 
            label=f'Best Threshold: {optimal_threshold:.2f}')

plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate (Aam logo ko galti se flag karna)')
plt.ylabel('True Positive Rate / Recall (Sahi Churn pakadna)')
plt.title('Receiver Operating Characteristic (ROC) - XGBoost', fontsize=14, fontweight='bold')
plt.legend(loc="lower right")
plt.grid(True, linestyle='--', alpha=0.6)
plt.show()

print(f"🎯  best recommended threshold: {optimal_threshold:.3f}")
# Step 1:setting the best new threshold 
custom_threshold = 0.51

# Step 2: changing the probability  to 0 to 1
# if chances are greater than 0.51  then answer is 1 
y_pred_custom = (y_prob_xgb >= custom_threshold).astype(int)

# Step 3: The Final Showdown Report 
from sklearn.metrics import classification_report

print(f"🔥 THE ULTIMATE REPORT (Threshold = {custom_threshold}):\n")
print(classification_report(y_test, y_pred_custom))