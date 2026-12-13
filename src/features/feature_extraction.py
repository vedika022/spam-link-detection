import pandas as pd

from src.features.url_features import (
    url_length,
    process_tld,
    special_char_count,
    digit_count,
    letter_count,
    http_secure,
    shortening_service,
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


# TRIAL :)

# from src.preprocessing.clean_data import clean_data
# # from features.feature_extraction import extract_features
# # from src.visualisation.eda import plot_feature_distribution,plot_correlation,plot_class_distribution)
# from pathlib import Path
# import pandas as pd

# csv_path = Path(__file__).resolve().parents[2] / "data" / "raw" / "malicious_phish.csv"
# df = pd.read_csv(csv_path)

# # data cleaning
# data = clean_data(df)
# features = extract_features(data)

# print(features.head())