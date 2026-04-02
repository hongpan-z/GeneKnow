"""Utility functions for creating argparse.Namespace objects in tests."""
import argparse
from typing import Any
from pathlib import Path


def create_namespace(**kwargs: Any) -> argparse.Namespace:
    """
    Create an argparse.Namespace object with the provided arguments.

    Args:
        **kwargs: Keyword arguments where keys become attribute names
                 and values become attribute values

    Returns:
        argparse.Namespace object with the specified attributes

    Examples:
        # Create namespace with single argument
        args = create_namespace(name="my_project")

        # Create namespace with multiple arguments
        args = create_namespace(
            name="my_project",
            genes=["TP53", "KRAS"],
            max_papers=5,
            outdir=Path("/tmp/output")
        )

        # Use in tests
        def test_function():
            mock_args = create_namespace(
                name="test",
                genes=["GeneA"],
                constraint=["cell_type"],
                outdir=Path("/tmp"),
                max_papers=3
            )
            result = process_args(mock_args)
    """
    return argparse.Namespace(**kwargs)


class NamespaceBuilder:
    """
    Builder pattern for creating argparse.Namespace objects.
    Useful when you need to build namespace incrementally.
    """

    def __init__(self):
        self._attrs = {}

    def with_attr(self, name: str, value: Any) -> "NamespaceBuilder":
        """Add a single attribute."""
        self._attrs[name] = value
        return self

    def with_attrs(self, **kwargs: Any) -> "NamespaceBuilder":
        """Add multiple attributes at once."""
        self._attrs.update(kwargs)
        return self

    def build(self) -> argparse.Namespace:
        """Build and return the Namespace object."""
        return argparse.Namespace(**self._attrs)


# Example usage and testing
if __name__ == "__main__":
    # Method 1: Simple function
    args1 = create_namespace(
        name="test_project",
        genes=["TP53", "KRAS"],
        outdir=Path("/tmp/output"),
        max_papers=3,
        verbose=True,
    )
    print(f"Method 1 - Project: {args1.name}, Genes: {args1.genes}")

    # Method 2: Builder pattern
    args2 = (
        NamespaceBuilder()
        .with_attr("name", "another_project")
        .with_attrs(genes=["BRCA1"], max_papers=5)
        .with_attr("constraint", ["t_cell"])
        .build()
    )
    print(f"Method 2 - Project: {args2.name}, Constraint: {args2.constraint}")
