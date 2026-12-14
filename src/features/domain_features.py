from collections import Counter
import pandas as pd 
import numpy as np

def calculate_entropy(value):

    if not value:
        return 0.0

    probabilities = [
        count / len(value)
        for count in Counter(value).values()
    ]

    return -sum(
        p * np.log2(p)
        for p in probabilities
    )


def extract_domain_features(data):

    data = data.copy()

    domain = (
        data['domain']
        .fillna('')
        .astype(str)
        .str.lower()
        .str.strip()
    )

    data['domain_len'] = domain.str.len()

    data['domain_digits'] = domain.str.count(r'[0-9]')

    data['domain_letters'] = domain.str.count(r'[a-z]')

    data['domain_hyphens'] = domain.str.count('-')

    data['domain_dots'] = domain.str.count(r'\.')

    data['domain_entropy'] = domain.apply(calculate_entropy)

    # Length of the longest individual label
    data['domain_max_label_len'] = domain.apply(
        lambda x: max(
            (len(part) for part in x.split('.')),
            default=0
        )
    )

    # data.drop(columns=['domain'], inplace=True)

    return data
