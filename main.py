from pathlib import Path
import pandas as pd

from src.preprocessing import preprocess_dataset
from src.train_models import split_data, train_models
from src.evaluation import run_evaluation

# Ruta base del proyecto
BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

# Asegurar carpetas
DATA_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)

# Rutas de archivos
input_csv = DATA_DIR / "dataset_pishing.csv"
processed_csv = DATA_DIR / "processed_dataset.csv"

# ================================
# Parte 1 – Exploración de datos
# ================================
df_raw = pd.read_csv(input_csv)

print("\n=== Cinco observaciones del dataset ===")
print(df_raw.head())

print("\n=== Distribución de la variable status ===")
print(df_raw['status'].value_counts())

# ================================
# Preprocesamiento + Features
# ================================
preprocess_dataset(str(input_csv), str(processed_csv))

# ================================
# Split + Entrenamiento
# ================================
X_train, y_train = split_data(str(processed_csv))
train_models(X_train, y_train)

# ================================
# Evaluación
# ================================
run_evaluation()