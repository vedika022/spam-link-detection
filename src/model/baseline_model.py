import numpy as np
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

model_name = "Logistic Regression"

def get_baseline_model():
    feature_transformer = ColumnTransformer(
        transformers=[
            (
                'url_text',
                TfidfVectorizer(
                    analyzer='char',
                    ngram_range=(3, 5),
                    min_df=2,
                    max_features=100_000,
                    sublinear_tf=True,
                    dtype=np.float32
                ),
                'url'
            ),
            (
                'numeric',
                StandardScaler(with_mean=False),
                make_column_selector(dtype_include='number')
            )
        ],
        remainder='drop'
    )

    return Pipeline([
        ('features', feature_transformer),
        ('classifier', LogisticRegression(
            max_iter=2000,
            random_state=42,
            tol=1e-3
        ))
    ])