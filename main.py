import pandas

from sklearn.preprocessing import StandardScaler

from sklearn.model_selection import GridSearchCV, StratifiedKFold

from sklearn.neighbors import KNeighborsClassifier


import matplotlib.pyplot as plt



if __name__ == "__main__":
	exo_planet_df = pandas.read_csv("./exoplanetes_dataset.csv")
	exo_planet_df.drop(columns=["star_id"], axis=1, inplace=True)

	X = exo_planet_df.drop(columns="confirmed_exoplanet", axis=1)
	y = exo_planet_df["confirmed_exoplanet"]


	standard_scaler_object = StandardScaler()
	X_normalised = standard_scaler_object.fit_transform(X)




	k_values = [k_value for k_value in range(1, 100, 2)]

	cross_validation_object = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
	grid_search_object = GridSearchCV(
		KNeighborsClassifier(),
		param_grid={"n_neighbors": k_values},
		scoring="f1",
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