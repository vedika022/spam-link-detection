import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from src.features.feature_extraction import extract_features
from src.features.url_features import having_ip_address


class FeatureExtractionTests(unittest.TestCase):
    def setUp(self):
        self.temp_directory = TemporaryDirectory()
        self.output_path = Path(self.temp_directory.name) / 'features.csv'

    def tearDown(self):
        self.temp_directory.cleanup()

    def test_extracts_domain_features_without_merging_duplicate_domains(self):
        data = pd.DataFrame({
            'url': [
                'https://example.com/login',
                'https://example.com/download'
            ],
            'Category': [0, 1]
        })

        features = extract_features(data, output_path=self.output_path)

        self.assertEqual(len(features), 2)
        self.assertEqual(features['domain'].tolist(), ['example.com'] * 2)
        self.assertIn('domain_len', features.columns)
        self.assertIn('domain_entropy', features.columns)
        self.assertEqual(features['Category'].tolist(), [0, 1])

    def test_supports_raw_type_column(self):
        data = pd.DataFrame({
            'url': ['http://test-site.example/path'],
            'type': ['phishing']
        })

        features = extract_features(data, output_path=self.output_path)

        self.assertEqual(features['Category'].tolist(), [2])

    def test_having_ip_address_accepts_ipv4_and_ipv6(self):
        self.assertEqual(having_ip_address('http://192.168.1.1/login'), 1)
        self.assertEqual(
            having_ip_address('http://[2001:db8::1]/login'),
            1
        )
        self.assertEqual(having_ip_address('https://example.com'), 0)


if __name__ == '__main__':
    unittest.main()
