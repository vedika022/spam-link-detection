import unittest

import pandas as pd

from src.model.baseline_model import get_baseline_model


class BaselineModelTests(unittest.TestCase):
    def test_fits_mixed_url_text_and_numeric_features(self):
        X = pd.DataFrame({
            'url': [
                'https://safe.example/account',
                'http://fake.example/verify',
                'https://shop.example/products',
                'http://bad.example/download'
            ] * 2,
            'url_len': [29, 27, 31, 29] * 2,
            'domain_entropy': [2.4, 2.8, 2.2, 2.6] * 2
        })
        y = [0, 1, 2, 3] * 2

        model = get_baseline_model()
        model.fit(X, y)

        self.assertEqual(model.predict(X).shape, (len(X),))


if __name__ == '__main__':
    unittest.main()
