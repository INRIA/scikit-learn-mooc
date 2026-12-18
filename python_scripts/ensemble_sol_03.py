# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     name: python3
# ---

# %% [markdown]
# # 📃 Solution for Exercise M6.03
#
# The aim of this exercise is to:
#
# * verifying if a random forest or a gradient-boosting decision tree overfit if
#   the number of estimators is not properly chosen;
# * use the early-stopping strategy to avoid adding unnecessary trees, to get
#   the best generalization performances.
#
# We use the California housing dataset to conduct our experiments.

# %%
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split

data, target = fetch_california_housing(return_X_y=True, as_frame=True)
target *= 100  # rescale the target in k$
data_train, data_test, target_train, target_test = train_test_split(
    data, target, random_state=0, test_size=10_320, train_size=5_000
)

# %% [markdown]
# ```{note}
# If you want a deeper overview regarding this dataset, you can refer to the
# Appendix - Datasets description section at the end of this MOOC.
# ```

# %% [markdown]
# Create a gradient boosting decision tree with `max_depth=5`,
# `learning_rate=0.5` and `random_state=0`.

# %%
# solution
from sklearn.ensemble import GradientBoostingRegressor

gbdt = GradientBoostingRegressor(
    max_depth=5, learning_rate=0.5, random_state=0
)

# %% [markdown]
#
# Also create a random forest with fully grown trees by setting
# `max_depth=None` and `random_state=0`.

# %%
# solution
from sklearn.ensemble import RandomForestRegressor

forest = RandomForestRegressor(max_depth=None, random_state=0)

# %% [markdown]
#
# For both the gradient-boosting and random forest models, create a validation
# curve using the training set to assess the impact of the number of trees on
# the performance of each model. Evaluate the list of parameters `param_range =
# np.array([1, 2, 5, 10, 20, 50, 100])` using 3-fold cross-validation
# (`cv=3`) and score it using `neg_mean_absolute_error`. Remember to set
# `negate_score=True` to recover the right sign of the Mean Absolute Error.

# %%
# solution
import numpy as np

from sklearn.model_selection import ValidationCurveDisplay

param_range = np.array([1, 2, 5, 10, 20, 50, 100])
disp = ValidationCurveDisplay.from_estimator(
    forest,
    data_train,
    target_train,
    param_name="n_estimators",
    param_range=param_range,
    cv=3,
    scoring="neg_mean_absolute_error",
    negate_score=True,
    std_display_style="errorbar",
    n_jobs=2,
)

_ = disp.ax_.set(
    xlabel="Number of trees in the forest",
    ylabel="Mean absolute error (k$)",
    title="Validation curve for random forest",
)

# %% [markdown]
# Random forest models improve when increasing the number of trees in the
# ensemble. However, the scores reach a plateau where adding new trees just
# makes fitting and scoring slower.
#
# Now repeat the analysis for the gradient boosting model.

# %%
# solution
disp = ValidationCurveDisplay.from_estimator(
    gbdt,
    data_train,
    target_train,
    param_name="n_estimators",
    param_range=param_range,
    cv=3,
    scoring="neg_mean_absolute_error",
    negate_score=True,
    std_display_style="errorbar",
    n_jobs=2,
)

_ = disp.ax_.set(
    xlabel="Number of trees in the gradient boosting model",
    ylabel="Mean absolute error (k$)",
    title="Validation curve for gradient boosting model",
)


# %% [markdown]
# Gradient boosting models overfit when the number of trees is too large. To
# avoid adding a new unnecessary tree, unlike random-forest gradient-boosting
# offers an early-stopping option. Internally, the algorithm uses an
# out-of-sample set to compute the generalization performance of the model at
# each addition of a tree. Thus, if the generalization performance is not
# improving for several iterations, it stops adding trees.
#
# Now, create a gradient-boosting model with `n_estimators=1_000` and
# `random_state=0`. This number of trees is certainly too large as we have
# seen above. Change the parameter `n_iter_no_change` such that the gradient
# boosting fitting stops after adding 5 trees to avoid deterioration of the
# overall generalization performance.

# %%
# solution
gbdt = GradientBoostingRegressor(
    n_estimators=1_000, n_iter_no_change=5, random_state=0
)
gbdt.fit(data_train, target_train)
gbdt.n_estimators_

# %% [markdown] tags=["solution"]
# We see that the number of trees used is far below 1000 with the current
# dataset. Training the gradient boosting model with the entire 1000 trees would
# have been detrimental.

# Please note that one should not hyperparameter tune the number of estimators
# for both random forest and gradient boosting models. In this exercise we only
# show model performance with varying `n_estimators` for educational purposes.

# %% [markdown]
# Estimate the generalization performance of this model again using the
# `sklearn.metrics.mean_absolute_error` metric but this time using the test set
# that we held out at the beginning of the notebook. Compare the resulting value
# with the values observed in the validation curve.

# %%
# solution
from sklearn.metrics import mean_absolute_error

error = mean_absolute_error(target_test, gbdt.predict(data_test))
print(f"On average, our GBDT regressor makes an error of {error:.2f} k$")

# %% [markdown] tags=["solution"]
# The MAE on the held-out test set is lower than the validation error shown on
# the right-hand side of the validation curve. Both estimates are within a few
# k$ of each other, so the cross-validation procedure and the outer train-test
# split roughly agree on the generalization performance of the model. The test
# error is lower because the final model is trained on the full training set,
# while each cross-validation model is trained on a smaller subset (two-thirds
# of it with `cv=3`). In general, the larger the number of training points, the
# lower the test error.
