

def clean_data(data):

    # Remove rows with missing URL or type
    data = data.dropna(subset=['url', 'type']).copy()

    # Convert URLs to strings and remove surrounding spaces
    data['url'] = data['url'].astype(str).str.strip()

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