# train.py
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

# 1. Create a dummy dataset (e.g., SaaS Churn factors: Age, Plan Type)
data = pd.DataFrame({
    'age': [25, 45, 30, 50, 22, 38],
    'plan': ['premium', 'basic', 'basic', 'premium', 'free', 'premium'],
    'churn': [0, 1, 0, 1, 1, 0]
})

X = data[['age', 'plan']]
y = data['churn']

# 2. Define the preprocessor using ColumnTransformer
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), ['age']),
        ('cat', OneHotEncoder(), ['plan'])
    ]
)

# 3. Create the production pipeline
pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression())
])

# 4. Train and save the artifact
pipeline.fit(X, y)
joblib.dump(pipeline, 'model_pipeline.pkl')
print("✅ Model trained and model_pipeline.pkl saved successfully!")