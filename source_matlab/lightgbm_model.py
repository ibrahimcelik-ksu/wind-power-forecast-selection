"""MATLAB pyrunfile giriş noktası. Her ufka ayrı LightGBM modeli eğitir."""
from lightgbm import LGBMRegressor
import numpy as np
from scipy.io import loadmat, savemat

def train_file(source, destination, name):
    data = loadmat(source)
    objective = "regression_l1" if name.endswith("MAE") else "regression"
    val, test = [], []
    for target in data["Y"].T:
        learner = LGBMRegressor(objective=objective, n_estimators=100,
                                num_leaves=15, learning_rate=0.03,
                                random_state=17, n_jobs=1, verbosity=-1)
        learner.fit(data["X"], target)
        val.append(learner.predict(data["V"]))
        test.append(learner.predict(data["T"]))
    savemat(destination, {"val": np.column_stack(val), "test": np.column_stack(test)})

if "girdi" in globals():
    train_file(str(girdi), str(cikti), str(model))
