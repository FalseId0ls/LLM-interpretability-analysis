"""Tiny helper to write .ipynb files (nbformat 4.5) without the nbformat package."""
import json
import hashlib


def _id(text, i):
    return hashlib.sha1(f"{i}:{text}".encode()).hexdigest()[:8]


def _lines(src):
    src = src.strip("\n")
    parts = src.split("\n")
    return [p + "\n" for p in parts[:-1]] + [parts[-1]]


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": _lines(src)}


def code(src, tags=None):
    meta = {"tags": tags} if tags else {}
    return {"cell_type": "code", "metadata": meta, "execution_count": None,
            "outputs": [], "source": _lines(src)}


def write(path, cells):
    for i, c in enumerate(cells):
        c["id"] = _id("".join(c["source"]), i)
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3 (.venv)", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
        f.write("\n")
