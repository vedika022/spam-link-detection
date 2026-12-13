import re
import warnings
from urllib.parse import urlparse


def _is_parseable_url(url):
    value = str(url).strip()
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", value):
        value = "http://" + value

    try:
        urlparse(value)
    except ValueError:
        return False

    return True

def clean_data(data):

    # Remove rows with missing URL or type
    data = data.dropna(subset=['url', 'type']).copy()

    # Convert URLs to strings and remove surrounding spaces
    data['url'] = data['url'].astype(str).str.strip()

    valid_urls = data["url"].map(_is_parseable_url)
    invalid_count = int((~valid_urls).sum())

    if invalid_count:
        # warnings.warn(
        #     f"Removing {invalid_count} malformed URLs",
        #     RuntimeWarning,
        #     stacklevel=2,
        # )
        data = data.loc[valid_urls].copy()

    # Remove www. only when it is a hostname prefix
    data['url'] = data['url'].str.replace(
        r'^(https?://)?www\.',
        lambda m: (
            m.group(1) or ''
        ),
        regex=True
    )

    # Encode target labels
    label_mapping = {
        'benign': 0,
        'defacement': 1,
        'phishing': 2,
        'malware': 3
    }

    data['Category'] = data['type'].map(label_mapping)

    # Remove any labels not present in the mapping
    data = data.dropna(subset=['Category']).copy()

    data['Category'] = data['Category'].astype(int)

    return data