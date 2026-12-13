import pandas as pd

from src.features.url_features import (
    url_length,
    process_tld,
    special_char_count,
    digit_count,
    letter_count,
    http_secure,
    shortening_service,
    abnormal_url,
    having_ip_address
)


def extract_features(data):

    urls = data['url']

    features = pd.DataFrame(index=data.index)

    # Basic URL features
    features['url_len'] = urls.apply(url_length)

    features['domain'] = urls.apply(process_tld)

    features['digits'] = urls.apply(digit_count)

    features['letters'] = urls.apply(letter_count)

    # Security-related features
    features['https'] = urls.apply(http_secure)

    features['Shortining_Service'] = urls.apply(
        shortening_service
    )

    features['having_ip_address'] = urls.apply(
        having_ip_address
    )

    features['abnormal_url'] =  urls.apply(abnormal_url)

    # Special character features
    special_features = urls.apply(special_char_count)

    special_features = pd.DataFrame(
        special_features.tolist(),
        index=data.index
    )

    features = pd.concat(
        [features, special_features],
        axis=1
    )

    # Target variable
    features['Category'] = data['Category']

    return features


