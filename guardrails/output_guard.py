"""Mask synthetic PII patterns and restrict web links by exact host."""

import re
from urllib.parse import urlsplit

ALLOWED_DOMAINS = frozenset({"zomato.com", "www.zomato.com", "help.zomato.com"})
EMAIL = re.compile(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b")
NUMBER = re.compile(r"(?<!\w)\+?\d+(?:[ -]\d+)*(?!\w)")
LINK = re.compile(
    r"(?i)(?:[a-z][a-z0-9+.-]*://|//|www\.)[^\s<>\[\]()\"']+"
    r"|(?<![\w@.-])(?:[a-z0-9-]+\.)+[a-z]{2,}(?:[/?#][^\s<>\[\]()\"']*)?\b"
)


def sanitize_output(text):
    def filter_link(match):
        url = match.group()
        clean = url.rstrip(".,;:!?")
        try:
            target = urlsplit(clean if "://" in clean or clean.startswith("//") else "//" + clean)
            allowed = (target.hostname in ALLOWED_DOMAINS and target.username is None
                       and target.scheme in ("", "http", "https"))
        except ValueError:
            allowed = False
        return (clean if allowed else "[link removed]") + url[len(clean):]

    def mask_number(match):
        value = match.group()
        digits = sum(char.isdigit() for char in value)
        return {10: "[mobile masked]", 16: "[card masked]"}.get(digits, value)

    text = LINK.sub(filter_link, EMAIL.sub("[email masked]", text))
    return NUMBER.sub(mask_number, text)
