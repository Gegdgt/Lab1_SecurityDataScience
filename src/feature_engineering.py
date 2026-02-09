import math
import re
from urllib.parse import urlparse


def url_length(url):
    return len(url)


def count_dots(url):
    return url.count('.')


def count_hyphens(url):
    return url.count('-')


def count_at(url):
    return url.count('@')


def count_digits(url):
    return sum(c.isdigit() for c in url)


def count_special_chars(url):
    return len(re.findall(r'[^a-zA-Z0-9]', url))


def has_ip(url):
    return int(bool(re.search(r'\d+\.\d+\.\d+\.\d+', url)))


def count_subdomains(url):
    return max(0, urlparse(url).netloc.count('.') - 1)


def uses_https(url):
    return int(url.startswith("https"))


def count_parameters(url):
    return url.count('?') + url.count('&')


def shannon_entropy(url):
    if len(url) == 0:
        return 0
    probs = [url.count(c) / len(url) for c in set(url)]
    return -sum(p * math.log2(p) for p in probs)


def relative_entropy(url):
    unique_chars = len(set(url))
    if unique_chars <= 1:
        return 0
    return shannon_entropy(url) / math.log2(unique_chars)


def non_alphanumeric_ratio(url):
    return count_special_chars(url) / len(url)


def digit_ratio(url):
    return count_digits(url) / len(url)


def path_length(url):
    return len(urlparse(url).path)
