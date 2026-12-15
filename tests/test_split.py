import unittest

import pandas as pd

from src.split.split import split_data


class SplitDataTests(unittest.TestCase):
    def test_domain_groups_do_not_cross_data_splits(self):
        rows = []
        labels = []
        for label in range(4):
            for domain_number in range(14):
                domain = f'class{label}-{domain_number}.example'
                for url_number in range(3):
                    rows.append({
                        'url': f'https://{domain}/path/{url_number}',
                        'domain': domain
                    })
                    labels.append(label)

        X = pd.DataFrame(rows)
        y = pd.Series(labels)
        X_train, X_val, X_test, _, _, _ = split_data(X, y)

        train_domains = set(X_train['domain'])
        val_domains = set(X_val['domain'])
        test_domains = set(X_test['domain'])

        self.assertFalse(train_domains & val_domains)
        self.assertFalse(train_domains & test_domains)
        self.assertFalse(val_domains & test_domains)


if __name__ == '__main__':
    unittest.main()
