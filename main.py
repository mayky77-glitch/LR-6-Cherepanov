from collections import Counter
from pathlib import Path
import os

# Блок настройки matplotlib для локального запуска в Docker и Visual Studio Code.
# Кэш сохраняется рядом с проектом, чтобы программа не падала из-за
# недоступных системных каталогов.
PROJECT_DIR = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_DIR / ".matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(PROJECT_DIR / ".cache"))
SHOW_PLOTS = os.environ.get("KMEANS_SHOW_PLOTS") == "1"

import matplotlib

if not SHOW_PLOTS:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


RANDOM_STATE = 59
CHARTS_DIR = PROJECT_DIR / "charts"
REPORTS_DIR = PROJECT_DIR / "reports"
CHARTS_DIR.mkdir(exist_ok=True)
REPORTS_DIR.mkdir(exist_ok=True)


def print_separator(title: str) -> None:
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def calculate_elbow(data, max_k: int = 10):
    # Блок поиска внутрикластерной суммы квадратов для метода локтя.
    wcss = []
    k_values = range(1, max_k + 1)
    for k in k_values:
        model = KMeans(n_clusters=k, init="k-means++", random_state=RANDOM_STATE, n_init=10)
        model.fit(data)
        wcss.append(model.inertia_)
    return list(k_values), wcss


def calculate_silhouette(data, max_k: int = 10):
    # Блок расчета silhouette score. Значение k=1 не используется,
    # потому что метрика требует минимум два кластера.
    scores = {}
    for k in range(2, max_k + 1):
        model = KMeans(n_clusters=k, init="k-means++", random_state=RANDOM_STATE, n_init=10)
        labels = model.fit_predict(data)
        scores[k] = silhouette_score(data, labels)
    return scores


def save_elbow_plot(k_values, wcss, output_path: Path, title: str) -> None:
    # Блок визуализации метода локтя.
    plt.figure(figsize=(8, 5))
    plt.plot(k_values, wcss, marker="o")
    plt.title(title)
    plt.xlabel("Количество кластеров k")
    plt.ylabel("WCSS")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    if SHOW_PLOTS:
        plt.show()
    plt.close()


def save_silhouette_plot(scores, output_path: Path, title: str) -> None:
    # Блок визуализации silhouette score.
    plt.figure(figsize=(8, 5))
    plt.plot(list(scores.keys()), list(scores.values()), marker="o")
    plt.title(title)
    plt.xlabel("Количество кластеров k")
    plt.ylabel("Silhouette score")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    if SHOW_PLOTS:
        plt.show()
    plt.close()


def print_kmeans_result(df: pd.DataFrame, model: KMeans, feature_names, title: str) -> None:
    # Блок вывода результатов кластеризации в консоль.
    print_separator(title)
    print("Набор данных с предсказанными кластерами:")
    print(df.head(25).to_string(index=False))
    print("\nПредсказанные кластеры для каждой точки данных:")
    print(model.labels_)
    print("\nКоординаты центроидов:")
    centroids = pd.DataFrame(model.cluster_centers_, columns=feature_names)
    print(centroids.to_string(index=False))
    print(f"\nВнутрикластерная сумма квадратов WCSS: {model.inertia_:.4f}")
    print(f"Количество итераций KMeans: {model.n_iter_}")
    cluster_sizes = {int(k): int(v) for k, v in sorted(Counter(model.labels_).items())}
    print(f"Размер каждого кластера: {cluster_sizes}")


def run_general_assignment() -> None:
    print_separator("ОБЩАЯ ЧАСТЬ: KMeans для make_blobs")

    # Блок генерации нормально распределенных данных.
    dataset, _ = make_blobs(
        n_samples=200,
        n_features=2,
        centers=4,
        cluster_std=0.5,
        random_state=RANDOM_STATE,
    )
    df = pd.DataFrame(dataset, columns=["var1", "var2"])

    # Блок выбора количества кластеров.
    k_values, wcss = calculate_elbow(df, max_k=10)
    silhouette_scores = calculate_silhouette(df, max_k=10)
    k_optimal = 4

    save_elbow_plot(
        k_values,
        wcss,
        CHARTS_DIR / "general_elbow.png",
        "Метод локтя для общего задания",
    )
    save_silhouette_plot(
        silhouette_scores,
        CHARTS_DIR / "general_silhouette.png",
        "Silhouette score для общего задания",
    )

    # Блок обучения модели KMeans.
    kmeans = KMeans(
        n_clusters=k_optimal,
        init="k-means++",
        random_state=RANDOM_STATE,
        n_init=10,
    )
    df["cluster"] = kmeans.fit_predict(df[["var1", "var2"]])

    print_kmeans_result(df, kmeans, ["var1", "var2"], "Результаты общей части")

    # Блок построения диаграммы рассеяния.
    plt.figure(figsize=(8, 6))
    plt.scatter(df["var1"], df["var2"], c=df["cluster"], cmap="viridis", s=40)
    plt.scatter(
        kmeans.cluster_centers_[:, 0],
        kmeans.cluster_centers_[:, 1],
        marker="X",
        c="red",
        s=180,
        label="Центроиды",
    )
    plt.title("Диаграмма рассеяния кластеров общего задания")
    plt.xlabel("var1")
    plt.ylabel("var2")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "general_clusters.png", dpi=180)
    if SHOW_PLOTS:
        plt.show()
    plt.close()


def run_individual_assignment() -> None:
    print_separator("ИНДИВИДУАЛЬНАЯ ЧАСТЬ: массив M по варианту 1")

    # Блок генерации массива M.
    # Вариант 1: первый параметр [0.1; 5], второй параметр [0.1; 3],
    # третий параметр принимает значения 10%, 20%, 80%, 90%.
    rng = np.random.default_rng(RANDOM_STATE)
    parameter_1 = rng.uniform(0.1, 5.0, size=120)
    parameter_2 = rng.uniform(0.1, 3.0, size=120)
    parameter_3 = rng.choice(["10%", "20%", "80%", "90%"], size=120)

    m_df = pd.DataFrame(
        {
            "parameter_1": parameter_1,
            "parameter_2": parameter_2,
            "parameter_3": parameter_3,
        }
    )

    # Блок преобразования категориального признака.
    # KMeans работает с числовыми расстояниями, поэтому процентные значения
    # переводятся в доли единицы.
    m_df["parameter_3_code"] = m_df["parameter_3"].map(
        {"10%": 0.1, "20%": 0.2, "80%": 0.8, "90%": 0.9}
    )
    feature_columns = ["parameter_1", "parameter_2", "parameter_3_code"]

    # Блок нормализации данных.
    # Масштабирование нужно, чтобы признак parameter_1 с диапазоном [0.1; 5]
    # не доминировал над остальными параметрами.
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(m_df[feature_columns])

    # Блок выбора количества кластеров для индивидуального массива.
    k_values, wcss = calculate_elbow(scaled_features, max_k=10)
    silhouette_scores = calculate_silhouette(scaled_features, max_k=10)
    k_optimal = max(silhouette_scores, key=silhouette_scores.get)

    save_elbow_plot(
        k_values,
        wcss,
        CHARTS_DIR / "individual_elbow.png",
        "Метод локтя для индивидуального массива M",
    )
    save_silhouette_plot(
        silhouette_scores,
        CHARTS_DIR / "individual_silhouette.png",
        "Silhouette score для индивидуального массива M",
    )

    # Блок обучения KMeans.
    model = KMeans(
        n_clusters=k_optimal,
        init="k-means++",
        random_state=RANDOM_STATE,
        n_init=10,
    )
    m_df["cluster"] = model.fit_predict(scaled_features)

    # Блок обратного преобразования центроидов в исходный масштаб признаков.
    original_centroids = scaler.inverse_transform(model.cluster_centers_)
    centroids_df = pd.DataFrame(original_centroids, columns=feature_columns)
    centroids_df["parameter_3_interpretation"] = centroids_df["parameter_3_code"].apply(
        lambda value: f"{round(value * 100):.0f}%"
    )

    print("\nНабор M с предсказанными кластерами:")
    print(m_df.head(25).to_string(index=False))
    print("\nПредсказанные кластеры для каждой записи массива M:")
    print(model.labels_)
    print("\nКоординаты центроидов в нормализованном пространстве:")
    print(pd.DataFrame(model.cluster_centers_, columns=feature_columns).to_string(index=False))
    print("\nКоординаты центроидов в исходном масштабе:")
    print(centroids_df.to_string(index=False))
    print(f"\nОптимальное k по silhouette score: {k_optimal}")
    print(f"Внутрикластерная сумма квадратов WCSS: {model.inertia_:.4f}")
    print(f"Количество итераций KMeans: {model.n_iter_}")
    cluster_sizes = {int(k): int(v) for k, v in sorted(Counter(model.labels_).items())}
    print(f"Размер каждого кластера: {cluster_sizes}")

    # Блок сохранения таблиц результатов для отчета.
    m_df.to_csv(REPORTS_DIR / "individual_clustered_dataset.csv", index=False, encoding="utf-8-sig")
    centroids_df.to_csv(REPORTS_DIR / "individual_centroids.csv", index=False, encoding="utf-8-sig")

    # Блок построения диаграммы рассеяния индивидуального массива.
    plt.figure(figsize=(8, 6))
    plt.scatter(
        m_df["parameter_1"],
        m_df["parameter_2"],
        c=m_df["cluster"],
        cmap="viridis",
        s=45,
    )
    plt.scatter(
        centroids_df["parameter_1"],
        centroids_df["parameter_2"],
        marker="X",
        c="red",
        s=180,
        label="Центроиды",
    )
    plt.title("Диаграмма рассеяния индивидуального массива M")
    plt.xlabel("parameter_1")
    plt.ylabel("parameter_2")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "individual_clusters.png", dpi=180)
    if SHOW_PLOTS:
        plt.show()
    plt.close()


def main() -> None:
    run_general_assignment()
    run_individual_assignment()
    print_separator("ФАЙЛЫ СФОРМИРОВАНЫ")
    print(f"Диаграммы сохранены в папке: {CHARTS_DIR}")
    print(f"Таблицы результатов сохранены в папке: {REPORTS_DIR}")


if __name__ == "__main__":
    main()
