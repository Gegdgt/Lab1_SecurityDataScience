import pandas as pd
from src.feature_engineering import *


def preprocess_dataset(input_path, output_path):
    df = pd.read_csv(input_path)

    # -------- Feature engineering (15 features) --------
    df['url_length'] = df['url'].apply(url_length)
    df['dots'] = df['url'].apply(count_dots)
    df['hyphens'] = df['url'].apply(count_hyphens)
    df['at'] = df['url'].apply(count_at)
    df['digits'] = df['url'].apply(count_digits)
    df['special_chars'] = df['url'].apply(count_special_chars)
    df['has_ip'] = df['url'].apply(has_ip)
    df['subdomains'] = df['url'].apply(count_subdomains)
    df['https'] = df['url'].apply(uses_https)
    df['params'] = df['url'].apply(count_parameters)
    df['entropy'] = df['url'].apply(shannon_entropy)
    df['relative_entropy'] = df['url'].apply(relative_entropy)
    df['nan_ratio'] = df['url'].apply(non_alphanumeric_ratio)
    df['digit_ratio'] = df['url'].apply(digit_ratio)
    df['path_length'] = df['url'].apply(path_length)

    # -------- Label cleaning / encoding (avoid NaN in y) --------
    # Normalizar: quitar espacios y poner todo en minúsculas
    df['status'] = df['status'].astype(str).str.strip().str.lower()

    # Si quieres ver qué viene en tu dataset, descomenta esta línea:
    # print("Valores únicos en status:", df['status'].unique())

    # Mapeo flexible (por si el dataset usa otras etiquetas)
    label_map = {
        'legit': 0,
        'legitimate': 0,
        'benign': 0,
        '0': 0,
        0: 0,

        'phishing': 1,
        'phish': 1,
        'malicious': 1,
        '1': 1,
        1: 1
    }

    df['status'] = df['status'].map(label_map)

    # Eliminar filas que no se pudieron mapear (evita NaN en y)
    df = df.dropna(subset=['status'])
    df['status'] = df['status'].astype(int)

    # -------- Cleanup --------
    # Ya no necesitamos guardar la URL como texto en el dataset final
    df = df.drop(columns=['url'])

    # Quitar duplicados
    df = df.drop_duplicates()

    # Guardar dataset procesado
    df.to_csv(output_path, index=False)
    return df
