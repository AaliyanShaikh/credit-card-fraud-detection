import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.metrics import classification_report
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
import warnings



warnings.filterwarnings('ignore')

df=pd.read_csv(r'C:\Users\shaik\OneDrive\Desktop\Machine Learning\CREDIT CARD FRAUD DETECTION\creditcard.csv')
print(df.head())

#Checking Data
print(df.columns)
print(df['Amount'])
print(df['Class'])
print(df.isnull().sum())

#Scaling remaining data
scaler=StandardScaler()
df['Amount']=scaler.fit_transform(df[['Amount']])
print(df['Amount'])

#Data cleaning
print(df.isnull().sum())
print(df.shape)
df=df.drop_duplicates()
print(df.shape)



#EDA
print(df['Class'].value_counts())
sns.countplot(x='Class',data=df)
#plt.show()
plt.figure(figsize=(12,15))
sns.heatmap(df.corr(),cmap='coolwarm')
#plt.show()

#Makiing Model
X=df.drop('Class',axis=1)
y=df['Class']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

#Logistic regression model
model=LogisticRegression()
model.fit(X_train,y_train)
y_pred=model.predict(X_test)
print(accuracy_score(y_test,y_pred))
y_pred = model.predict_proba(X_test)[:,1]
y_pred = (y_pred > 0.3).astype(int)
print(classification_report(y_test, y_pred))
np.set_printoptions(threshold=np.inf)
print(confusion_matrix(y_test,y_pred))
#print(y_pred)

#Balancing data
from imblearn.over_sampling import SMOTE

sm = SMOTE(random_state=42)
X_train_res, y_train_res = sm.fit_resample(X_train, y_train)
model.fit(X_train_res, y_train_res)


#Testing models
y_pred=model.predict(X_test)
print(classification_report(y_test, y_pred))

#Model is too aggressive
probs = model.predict_proba(X_test)[:, 1]
y_pred = (probs > 0.5).astype(int)
print(classification_report(y_test, y_pred))

#logistic regression with balanced class weight
model=LogisticRegression(class_weight='balanced')
model.fit(X_train, y_train)
y_pred=model.predict(X_test)
print(classification_report(y_test, y_pred))
probs = model.predict_proba(X_test)[:,1]
y_pred = (probs > 0.7).astype(int)
print(classification_report(y_test, y_pred))

#Switching models
'''
model = RandomForestClassifier(n_estimators=100,class_weight='balanced',random_state=42)
model.fit(X_train, y_train)

probs = model.predict_proba(X_test)[:,1]

y_pred = (probs > 0.5).astype(int)
print('--------------------------------------------------')

print(classification_report(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))
'''
#Decision tree
dt_model = DecisionTreeClassifier(
    max_depth=5,              # control overfitting
    class_weight='balanced', # handle imbalance
    random_state=42
)

# Train
dt_model.fit(X_train, y_train)

# Predict
y_pred_dt = dt_model.predict(X_test)

# Evaluation
print("Decision Tree Results")
print(classification_report(y_test, y_pred_dt))
print(confusion_matrix(y_test, y_pred_dt))


#Naive bayes
# Create model
nb_model = GaussianNB()

# Train
nb_model.fit(X_train, y_train)

# Predict
y_pred_nb = nb_model.predict(X_test)

# Evaluation
print("Naive Bayes Results")
print(classification_report(y_test, y_pred_nb))
print(confusion_matrix(y_test, y_pred_nb))


#Using XG Boost
from xgboost import XGBClassifier

model = XGBClassifier(n_estimators=200,learning_rate=0.05,max_depth=5, scale_pos_weight= len(y_train[y_train==0]) / len(y_train[y_train==1]),random_state=42)

model.fit(X_train, y_train)
probs = model.predict_proba(X_test)[:,1]
y_pred = (probs > 0.8).astype(int)
print(classification_report(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))

''' best model'''


# 1. IMPORTS

from xgboost import XGBClassifier
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np

# 2. HANDLE IMBALANCE (VERY IMPORTANT)

scale_pos_weight = len(y_train[y_train == 0]) / len(y_train[y_train == 1])


# 3. MODEL

model = XGBClassifier(
    random_state=42,
    use_label_encoder=False,
    eval_metric='logloss',
    scale_pos_weight=scale_pos_weight
)

# 4. HYPERPARAMETER SPACE

param_dist = {
    'n_estimators': [100, 200, 300],
    'max_depth': [4, 5, 6, 7],
    'learning_rate': [0.01, 0.05, 0.1],
    'subsample': [0.8, 1],
    'colsample_bytree': [0.8, 1],
    'gamma': [0, 0.1, 0.2]
}


# 5. RANDOM SEARCH (FAST)

random_search = RandomizedSearchCV(
    estimator=model,
    param_distributions=param_dist,
    n_iter=10,                 # increase to 20+ if you want better tuning
    scoring='f1',              # IMPORTANT for fraud detection
    cv=3,
    verbose=2,
    n_jobs=-1,
    random_state=42
)

random_search.fit(X_train, y_train)

# 6. BEST MODEL

best_model = random_search.best_estimator_

print("Best Parameters:")
print(random_search.best_params_)


# 7. PREDICTING PROBABILITIES

probs = best_model.predict_proba(X_test)[:, 1]


# 8. APPLYING THRESHOLD 

threshold = 0.8   
y_pred = (probs > threshold).astype(int)


# 9. EVALUATION

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))





