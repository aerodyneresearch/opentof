"""
Creates "AutoOpenTof Tutorial.html" in the main folder from docs/user-guide/automatic-processing.md

    python docs/make_tutorial_html.py

The HTML file is for users who have no program to show .md files. It is a single file that opens in
any browser, also without an internet connection: the pictures are stored inside, and the sections of
runner.md that the tutorial links to are added at the end.

Run this again after every change to the tutorial, and never edit the HTML file itself. Needs the
package mistune, which is installed together with Jupyter (or: pip install mistune).
"""

import base64
import re
from pathlib import Path

import mistune

DOCS = Path(__file__).resolve().parent
TUTORIAL = DOCS / "user-guide" / "automatic-processing.md"
RUNNER = DOCS / "user-guide" / "runner.md"
OUTPUT = DOCS.parent / "AutoOpenTof Tutorial.html"

STYLE = """
:root { color-scheme: light; }
body { font: 16px/1.6 "Segoe UI", system-ui, sans-serif; color: #1f2328; background: #fff;
       max-width: 900px; margin: 0 auto; padding: 24px 20px 80px; }
h1, h2, h3 { line-height: 1.25; margin: 1.8em 0 .6em; }
h1 { font-size: 1.9em; margin-top: .5em; }
h2 { font-size: 1.45em; border-bottom: 1px solid #d1d9e0; padding-bottom: .25em; }
h3 { font-size: 1.15em; }
a { color: #0b5cad; }
img { max-width: 100%; height: auto; }
code { font: .88em Consolas, monospace; background: #f0f2f4; padding: .15em .35em; border-radius: 4px;
       overflow-wrap: anywhere; }
pre { background: #f6f8fa; border: 1px solid #d1d9e0; border-radius: 6px; padding: 12px 14px;
      overflow-x: auto; line-height: 1.45; }
pre code { background: none; padding: 0; overflow-wrap: normal; }
table { border-collapse: collapse; width: 100%; margin: 1em 0; }
th, td { border: 1px solid #d1d9e0; padding: 6px 10px; text-align: left; vertical-align: top; }
th { background: #f6f8fa; }
li { margin: .25em 0; }
nav { background: #f6f8fa; border: 1px solid #d1d9e0; border-radius: 6px; padding: 10px 18px; }
nav ul { margin: .3em 0; padding-left: 1.2em; }
@media print { body { max-width: none; padding: 0; } pre { white-space: pre-wrap; } }
"""


def anchor(title):
    """The name that GitHub gives to a heading, which the links in the .md files use."""
    text = re.sub(r"<[^>]+>", "", title).lower()
    return re.sub(r"[^\w\- ]", "", text).strip().replace(" ", "-")


def section(text, name):
    """The section of a .md file whose heading has this link name, up to the next heading like it."""
    in_code, found, level = False, [], 0
    for line in text.splitlines():
        in_code ^= line.lstrip().startswith("```")
        heading = None if in_code else re.match(r"(#+) (.+)", line)
        if found and heading and len(heading[1]) <= level:
            break
        if found or (heading and anchor(heading[2]) == name):
            level = level or len(heading[1])
            found.append(line)
    if not found:
        raise SystemExit(f"{RUNNER.name} has no section #{name}, but the tutorial links to it")
    # Make its headings one level smaller, because they go below "More details"
    shift, in_code = 3 - level, False
    for i, line in enumerate(found):
        in_code ^= line.lstrip().startswith("```")
        if not in_code and re.match(r"#+ ", line):
            found[i] = "#" * shift + line if shift > 0 else line
    return "\n".join(found)


class Renderer(mistune.HTMLRenderer):
    """Like the normal one, but headings can be linked to and pictures are stored in the page."""

    def __init__(self):
        super().__init__(escape=True)
        self.headings = []  # (level, link name, title)

    def heading(self, text, level, **attrs):
        self.headings.append((level, anchor(text), text))
        return f'<h{level} id="{anchor(text)}">{text}</h{level}>\n'

    def image(self, text, url, title=None):
        data = base64.b64encode((TUTORIAL.parent / url).read_bytes()).decode()
        return f'<img alt="{mistune.escape(text)}" src="data:image/png;base64,{data}">'


def main():
    text = TUTORIAL.read_text(encoding="utf-8")
    runner = RUNNER.read_text(encoding="utf-8")

    # Find the sections of runner.md that the tutorial links to. These may link to further ones
    # themselves (as "#name"); the loop also visits those, because it runs until the end of the list.
    names = list(dict.fromkeys(re.findall(r"\(runner\.md#([\w\-]+)\)", text)))
    for name in names:
        names += [n for n in dict.fromkeys(re.findall(r"\(#([\w\-]+)\)", section(runner, name))) if n not in names]
    sections = [section(runner, name) for name in names]

    # Leave out a section that is already part of another one, and add the others at the end
    def titles(part):
        return [anchor(title) for title in re.findall(r"^#+ (.+)$", part, re.M)]

    sections = [part for part in sections
                if not any(titles(part)[0] in titles(other)[1:] for other in sections)]
    if sections:
        text += "\n\n## More details\n\n" + "\n\n".join(sections)
    text = text.replace("(runner.md#", "(#")

    renderer = Renderer()
    body = mistune.create_markdown(renderer=renderer, plugins=["table"])(text)

    # Check before writing: every link must lead somewhere, in this page or on the internet
    ids = [name for _, name, _ in renderer.headings]
    for link in re.findall(r'href="([^"]*)"', body):
        if not link.startswith("https://") and link[1:] not in ids:
            raise SystemExit(f"This link would not work in the HTML file: {link}")
    if len(ids) != len(set(ids)):
        raise SystemExit("Two headings have the same name, so links to them would not work")

    # Table of contents after the title
    items = "".join(f'<li><a href="#{name}">{title}</a></li>\n'
                    for level, name, title in renderer.headings if level == 2)
    body = body.replace("</h1>\n", f"</h1>\n<nav><strong>Contents</strong><ul>\n{items}</ul></nav>\n", 1)

    title = renderer.headings[0][2]
    OUTPUT.write_text(
        "<!DOCTYPE html>\n<!-- Made by docs/make_tutorial_html.py. Don't edit this file, edit "
        f'docs/user-guide/{TUTORIAL.name}. -->\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>AutoOpenTof - {title}</title>\n<style>{STYLE}</style>\n</head>\n<body>\n{body}</body>\n</html>\n",
        encoding="utf-8")
    print(f"Created {OUTPUT} ({OUTPUT.stat().st_size / 1024:.0f} kB)")


if __name__ == "__main__":
    main()
