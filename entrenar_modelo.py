import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
import joblib

# Generar datos
np.random.seed(42)
n = 200
data = {
    'Semestre': np.random.randint(1, 11, n),
    'Minutos_Trayecto': np.random.randint(20, 180, n),
    'Asistencia': np.random.randint(40, 100, n),
    'Actividades': np.random.randint(30, 100, n),
    'Estres': np.random.randint(10, 100, n),
    'Trabaja': np.random.choice(['Si', 'No'], n),
    'Jornada': np.random.choice(['Diurna', 'Nocturna'], n)
}
df = pd.DataFrame(data)

df['Riesgo'] = np.where(
    (df['Asistencia'] < 65) | (df['Actividades'] < 60) | (df['Estres'] > 85),
    1, 0
)

categorical_cols = ['Trabaja', 'Jornada']
numeric_cols = ['Semestre', 'Minutos_Trayecto', 'Asistencia', 'Actividades', 'Estres']

preprocessor = ColumnTransformer(
    transformers=[
        ('num', 'passthrough', numeric_cols),
        ('cat', OneHotEncoder(drop='first'), categorical_cols)
    ])

model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(max_iter=1000))
])

X = df[numeric_cols + categorical_cols]
y = df['Riesgo']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
model.fit(X_train, y_train)

joblib.dump(model, 'modelo_estres.pkl')
print("Modelo guardado exitosamente con la versión local de scikit-learn")