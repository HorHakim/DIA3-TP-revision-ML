import pandas
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, StratifiedShuffleSplit
from sklearn.neighbors import KNeighborsClassifier
import matplotlib.pyplot as plt

from sklearn.utils import resample
import seaborn


def resample_dataset(df, target):
	df_majority = df[df[target] == 1]
	df_minority = df[df[target] == 0]

	df_minority_upsampled = resample(
		df_minority,
		replace=True,
		n_samples=len(df_majority),  # 315 samples
		random_state=42
	)

	df_balanced = pandas.concat([df_majority, df_minority_upsampled])
	return df_balanced




if __name__ == "__main__":
	exo_planet_df = pandas.read_csv("./exoplanetes_dataset.csv")
	exo_planet_df.drop(columns=["star_id"], inplace=True)

	corr_matrix = exo_planet_df.corr()
	plt.figure(figsize=(8, 8))
	seaborn.heatmap(corr_matrix, annot=False, cmap="coolwarm", linewidths=0.5)
	plt.title("Matrice de corrélation")
	plt.show()

	exo_planet_df = resample_dataset(exo_planet_df, target="confirmed_exoplanet")



	X = exo_planet_df.drop(columns="confirmed_exoplanet")
	y = exo_planet_df["confirmed_exoplanet"]


	standard_scaler_object = StandardScaler()
	X_normalised = standard_scaler_object.fit_transform(X)



	k_values = [k_value for k_value in range(1, 100, 2)]

	cross_validation_object = StratifiedShuffleSplit(n_splits=100, test_size=0.2, random_state=42)
	grid_search_object = GridSearchCV(
		KNeighborsClassifier(),
		param_grid={"n_neighbors": k_values},
		scoring="accuracy",
		cv=cross_validation_object,
		n_jobs=-1,
		return_train_score=True,
		verbose=True
		)

	grid_search_object.fit(X_normalised, y)
	best_k = grid_search_object.best_params_["n_neighbors"]
	best_f1 = grid_search_object.best_score_
	print(f"Ma meilleure valeur de k {best_k}")
	print(f"Mon meilleur f1 score {best_f1}")

	mean_f1_scores = grid_search_object.cv_results_["mean_test_score"]


	plt.figure(figsize=(15, 6))
	plt.plot(k_values, mean_f1_scores)
	plt.show()