"""LangChain drawback demo: the request is one layer away from you.

No API call. Shows what with_structured_output binds to the model (you
need an internal attribute to see it) and how many extra packages
langchain-openai brings compared with the plain OpenAI SDK.
"""

import re
from textwrap import shorten
from importlib.metadata import PackageNotFoundError, requires

from approaches.langchain_structured import build_chain

DIRECT = ("openai", "pydantic", "python-dotenv")
HIDDEN = {"ls_structured_output_format"}  # tracing metadata, not sent


def bound_request(method: str) -> dict[str, str]:
    """The request settings LangChain adds for one method (shortened)."""
    chain = build_chain(1000, method)
    # Internal attribute: there is no public way to print the request.
    kwargs = chain.first.steps__["raw"].kwargs
    return {key: shorten(str(value), 66) for key, value in kwargs.items()
            if key not in HIDDEN}


def package_tree(name: str, seen: set[str]) -> set[str]:
    """All installed packages `name` needs (without extras)."""
    key = name.lower().replace("_", "-")
    if key in seen:
        return seen
    try:
        reqs = requires(name) or []
    except PackageNotFoundError:
        return seen
    seen.add(key)
    for req in reqs:
        if "extra ==" not in req:
            package_tree(re.split(r"[ ;<>=!\[~(]", req)[0], seen)
    return seen


def extra_packages() -> list[str]:
    """Packages langchain-openai adds on top of the direct stack."""
    direct: set[str] = set()
    for name in DIRECT:
        package_tree(name, direct)
    return sorted(package_tree("langchain-openai", set()) - direct)
