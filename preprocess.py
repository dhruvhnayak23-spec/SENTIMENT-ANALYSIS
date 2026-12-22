import re


def clean_text(text):
    text = text.lower()
    text = re.sub(r"https?://\S+", " ", text)          # links
    text = re.sub(r"\$[a-z]{1,6}\b", " ticker ", text)  # $AAPL -> ticker
    text = re.sub(r"\d+(?:[.,]\d+)*", " num ", text)    # numbers
    return re.sub(r"\s+", " ", text).strip()
