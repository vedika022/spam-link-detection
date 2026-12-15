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
from src.features.domain_features import extract_domain_features
from pathlib import Path


def extract_features(data, output_path=None):

    
    path = Path(output_path) if output_path is not None else (
        Path(__file__).resolve().parents[2]
        / 'data'
        / 'processed'
        / 'new.csv'
    )

    if path.exists() :
        return pd.read_csv(path)

    if 'url' not in data.columns:
        raise ValueError("Input data must contain a 'url' column")

    urls = data['url'].fillna('').astype(str)

    features = pd.DataFrame(index=data.index)
    features['url'] = urls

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

    # Domain features
    domain_features = extract_domain_features(
        features[['domain']].copy()
    )

    merged_df = pd.concat(
        [features, domain_features.drop(columns=['domain'])],
        axis=1
    )

    # Target variable
    if 'Category' in data.columns:
        merged_df['Category'] = data['Category'].values
    elif 'type' in data.columns:
        label_mapping = {
            'benign': 0,
            'defacement': 1,
            'phishing': 2,
            'malware': 3
        }
        merged_df['Category'] = (
            data['type'].astype(str).str.lower().map(label_mapping)
        )


    path.parent.mkdir(parents=True, exist_ok=True)
    merged_df.to_csv(path, index=False)
    return merged_df


