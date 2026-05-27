"""tokopt CLI entry point."""

from __future__ import annotations

import click


@click.group()
@click.version_option()
def main() -> None:
    """tokopt — post-hoc BPE tokenizer adaptation."""


@main.command()
def info() -> None:
    """Print package info."""
    from tokopt import __version__

    click.echo(f"tokopt {__version__}")


if __name__ == "__main__":
    main()
