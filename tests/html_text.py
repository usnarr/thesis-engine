"""Read the title and the visible text of an HTML page in linear time."""

import html
import re
from typing import NamedTuple

# `html.parser` of Python 3.12.9 takes quadratic time on unclosed comments and tags.
TOKEN = re.compile(
    r"<!--.*?(?:-->|\Z)"
    # The hidden XBRL facts in `ix:header` can name another form before the cover page does.
    r"|<(script|style|ix:header)\b.*?(?:</\1[^<>]*>|\Z)"
    r"|<(?P<tag>/?[a-z][^\s<>/]*)[^<>]*>?"
    r"|<[!?][^<>]*>?",
    re.DOTALL | re.IGNORECASE,
)
BLOCKS = {
    *("address", "blockquote", "body", "br", "caption", "center", "dd", "div", "dl", "dt"),
    *("h1", "h2", "h3", "h4", "h5", "h6", "hr", "li", "ol", "p", "pre", "table", "tbody"),
    *("td", "tfoot", "th", "thead", "tr", "ul"),
}
HYPHENS = str.maketrans(dict.fromkeys("\u2010\u2011\u2012\u2013", "-"))


class Html(NamedTuple):
    """The title and the visible text of a page, each on one line with plain hyphens."""

    is_html: bool
    title: str
    text: str


def join_text(parts: list[str]) -> str:
    return " ".join(html.unescape("".join(parts)).translate(HYPHENS).split())


def read_html(source: str) -> Html:
    """Split a page into its title and its visible text.

    An inline tag adds no space, because a filing can change the font inside a word.
    Raise `ValueError` if a character reference has more digits than Python converts.
    """
    parts: dict[str, list[str]] = {"head": [], "title": [], "body": []}
    place = outer = "body"
    is_html = False
    position = 0
    for token in TOKEN.finditer(source):
        parts[place].append(source[position : token.start()])
        position = token.end()
        tag = (token["tag"] or "").lower()
        if tag == "html":
            is_html = True
        elif tag == "head":
            place = "head"
        elif tag in ("/head", "body"):
            place = "body"
        elif tag == "title" and place != "title":
            outer, place = place, "title"
        elif tag == "/title":
            place = outer
        if tag.removeprefix("/") in BLOCKS:
            parts[place].append(" ")
    parts[place].append(source[position:])
    return Html(is_html, join_text(parts["title"]), join_text(parts["body"]))
