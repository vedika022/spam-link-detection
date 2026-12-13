import re
import ipaddress

from urllib.parse import urlparse
from tld import get_tld

def parse_url(url):

    url = str(url).strip()

    if not re.match(r'^[a-zA-Z][a-zA-Z0-9+.-]*://', url):
        url = 'http://' + url

    return urlparse(url)

# ------------------------------------------------
# 1. URL LENGTH
# ------------------------------------------------

def url_length(url):
    return len(str(url))


# ------------------------------------------------
# 2. DOMAIN EXTRACTION
# ------------------------------------------------

def process_tld(url):

    try:
        res = get_tld(
            url,
            as_object=True,
            fail_silently=False,
            fix_protocol=True
        )

        return res.parsed_url.netloc

    except Exception:
        return None


# ------------------------------------------------
# 3. SPECIAL CHARACTER COUNTS
# ------------------------------------------------

def special_char_count(url):

    features = [
        '@', '?', '-', '=', '.',
        '#', '%', '+', '$', '!',
        '*', ',', '//'
    ]

    return {
        char: url.count(char)
        for char in features
    }


# ------------------------------------------------
# 4. DIGIT COUNT
# ------------------------------------------------

def digit_count(url):

    return sum(char.isdigit() for char in url)


# ------------------------------------------------
# 5. LETTER COUNT
# ------------------------------------------------

def letter_count(url):

    return sum(char.isalpha() for char in url)


# ------------------------------------------------
# 6. HTTPS CHECK
# ------------------------------------------------

def http_secure(url):

    parsed = parse_url(url)

    return int(parsed.scheme.lower() == 'https')


# ------------------------------------------------
# 7. URL SHORTENING SERVICE CHECK
# ------------------------------------------------

SHORTENING_SERVICES = {
    'bit.ly',
    'goo.gl',
    'shorte.st',
    'x.co',
    'ow.ly',
    't.co',
    'tinyurl.com',
    'is.gd',
    'buff.ly',
    'rebrand.ly',
    'cutt.ly',
    'lnkd.in',
    'v.gd'
}


def shortening_service(url):

    hostname = parse_url(url).hostname

    if not hostname:
        return 0

    hostname = hostname.lower()

    return int(
        any(
            hostname == service or hostname.endswith('.' + service)
            for service in SHORTENING_SERVICES
        )
    )


# ------------------------------------------------
# 8. abnormal url CHECK
# ------------------------------------------------

def abnormal_url(url):

    hostname = parse_url(url).hostname

    if not hostname:
        return 0

    try:
        ipaddress.ip_address(hostname)
        return 1

    except ValueError:
        return 0

# IP check

def having_ip_address(url):
    match = re.search(
        '(([01]?\\d\\d?|2[0-4]\\d|25[0-5])\\.([01]?\\d\\d?|2[0-4]\\d|25[0-5])\\.([01]?\\d\\d?|2[0-4]\\d|25[0-5])\\.'
        '([01]?\\d\\d?|2[0-4]\\d|25[0-5])\\/)|'  # IPv4
        '(([01]?\\d\\d?|2[0-4]\\d|25[0-5])\\.([01]?\\d\\d?|2[0-4]\\d|25[0-5])\\.([01]?\\d\\d?|2[0-4]\\d|25[0-5])\\.'
        '([01]?\\d\\d?|2[0-4]\\d|25[0-5])\\/)|'  # IPv4 with port
        '((0x[0-9a-fA-F]{1,2})\\.(0x[0-9a-fA-F]{1,2})\\.(0x[0-9a-fA-F]{1,2})\\.(0x[0-9a-fA-F]{1,2})\\/)' # IPv4 in hexadecimal
        '(?:[a-fA-F0-9]{1,4}:){7}[a-fA-F0-9]{1,4}|'
        '([0-9]+(?:\.[0-9]+){3}:[0-9]+)|'
        '((?:(?:\d|[01]?\d\d|2[0-4]\d|25[0-5])\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d\d|\d)(?:\/\d{1,2})?)', url)  # Ipv6
    if match:
        return 1
    else:
        return 0