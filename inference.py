import argparse
from pathlib import Path
import joblib
import pandas as pd
from sklearn.metrics import r2_score, mean_absolute_error, root_mean_squared_error

import modules.pipeline_utils
import modules.validator


def parse_args():
    parser = argparse.ArgumentParser(description="Инференс модели предсказания стоимости аренды.")
    parser.add_argument(
        "--test_path",
        type=str,
        required=True,
        help="Путь к сырой тестовой выборке (в формате .csv)"
    )
    parser.add_argument(
        "--preprocessor_path",
        type=str,
        default="models/preprocessor_pipeline.joblib",
        help="Путь к сохранённому файлу препроцессора (.joblib)"
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default="models/best_model.joblib",
        help="Путь к сохранённому файлу модели (.joblib)"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    test_path = Path(args.test_path)
    preprocessor_path = Path(args.preprocessor_path)
    model_path = Path(args.model_path)

    for path in (test_path, preprocessor_path, model_path):
        if not path.exists():
            raise FileNotFoundError(f"Файл не найден: {path}")


    preprocessor = joblib.load(preprocessor_path)
    model = joblib.load(model_path)
    test_df = pd.read_csv(test_path)

    target_col = "rent_rub"
    if target_col not in test_df.columns:
        raise ValueError(f"В тестовом файле отсутствует целевая колонка '{target_col}'.")


    X_test_raw = test_df.drop(columns=[target_col])
    y_test = test_df[target_col]

    X_test_ready = preprocessor.transform(X_test_raw)
    predictions = model.predict(X_test_ready)


    r2 = r2_score(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)
    rmse = root_mean_squared_error(y_test, predictions)

    print(f"Результаты на тесте ({test_path.name}):")
    print(f"R2={r2:.4f} | MAE={mae:.2f} | RMSE={rmse:.2f}")


    output_dir = test_path.parent
    test_filename = test_path.stem


    result_df = test_df.copy()
    result_df["predict"] = predictions
    predicts_file = output_dir / f"{test_filename}_predicts.csv"
    result_df.to_csv(predicts_file, index=False)


    metrics_file = output_dir / f"{test_filename}_metrics.txt"
    metrics_line = f"R2={r2:.4f}|MAE={mae:.2f}|RMSE={rmse:.2f}"
    metrics_file.write_text(metrics_line, encoding="utf-8")

    print(f"Предсказания сохранены в: {predicts_file}")
    print(f"Метрики сохранены в:      {metrics_file}")


if __name__ == "__main__":
    main()
