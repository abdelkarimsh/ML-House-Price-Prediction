from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor

from config import MODEL_RANDOM_STATE


def create_pipeline():

    pipeline = Pipeline([
        ("model", RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            random_state=MODEL_RANDOM_STATE
        ))
    ])

    return pipeline
