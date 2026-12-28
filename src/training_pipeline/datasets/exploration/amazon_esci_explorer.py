from pathlib import Path

import pyarrow.compute as pc

from training_pipeline.datasets.exploration.parquet_inspector import (
    ParquetInspector
)


def inspect_parquet(file_path: str | Path) -> None:
    """Display basic information about a Parquet file."""
    inspector = ParquetInspector(file_path)

    print(f"Total rows: {inspector.get_row_count():,}")
    print(f"Total row groups: {inspector.get_row_group_count():,}")
    print(f"Schema:\n{inspector.get_schema()}")

    sample = inspector.get_sample()

    if sample is not None:
        print(sample.to_pandas().to_string())

    file_size = inspector.get_file_size_bytes() / (1024 ** 2)
    print(f"File size: {file_size:.2f} MiB")


def print_distribution(distribution: dict) -> None:
    """Display counts and percentages for a distribution."""
    total = sum(distribution.values())

    for value, count in distribution.items():
        percentage = count / total * 100

        print(f"{value}: {count:,} ({percentage:.2f}%)")


def analyze_relevance_distribution(file_path: str | Path) -> None:
    """Display the distribution of ESCI relevance labels."""
    inspector = ParquetInspector(file_path)

    distribution = inspector.get_column_distribution("esci_label")

    print_distribution(distribution)


def analyze_split_distribution(file_path: str | Path) -> None:
    """Display the distribution of dataset splits."""
    inspector = ParquetInspector(file_path)

    distribution = inspector.get_column_distribution("split")

    print_distribution(distribution)


def analyze_locale_distribution(file_path: str | Path) -> None:
    """Display the distribution of product marketplaces."""
    inspector = ParquetInspector(file_path)

    distribution = inspector.get_column_distribution("product_locale")

    print_distribution(distribution)


def analyze_unique_counts(
    examples_path: str | Path,
    products_path: str | Path
) -> None:
    """Display distinct query and product counts."""
    examples = ParquetInspector(examples_path)
    products = ParquetInspector(products_path)

    print(f"Unique query IDs: {examples.get_unique_count('query_id'):,}")
    print(f"Unique query texts: {examples.get_unique_count('query'):,}")
    print(f"Unique example product IDs: {examples.get_unique_count('product_id'):,}")
    print(f"Unique catalog product IDs: {products.get_unique_count('product_id'):,}")


def analyze_relevance_by_split(file_path: str | Path) -> None:
    """Display relevance label distributions for each dataset split."""
    inspector = ParquetInspector(file_path)

    table = inspector.read_columns(["split", "esci_label"])

    for split in table.column("split").drop_null().unique().to_pylist():
        filtered = table.filter(
            pc.equal(table.column("split"), split)
        )

        distribution = {
            item["values"]: item["counts"]
            for item in filtered.column("esci_label").value_counts().to_pylist()
        }

        print(f"\nSplit: {split}")
        print_distribution(distribution)


def analyze_missing_attributes(file_path: str | Path) -> None:
    """Display missing-value statistics for product attributes."""
    inspector = ParquetInspector(file_path)

    columns = [
        "product_title",
        "product_description",
        "product_bullet_point",
        "product_brand",
        "product_color"
    ]

    total = inspector.get_row_count()

    for column in columns:
        values = inspector.read_columns([column]).column(column)

        null_count = values.null_count

        blank_count = pc.sum(
            pc.equal(pc.utf8_trim_whitespace(values), "")
        ).as_py() or 0

        missing_count = null_count + blank_count
        percentage = missing_count / total * 100

        print(
            f"{column}: {missing_count:,} ({percentage:.2f}%) "
            f"[null: {null_count:,}, blank: {blank_count:,}]"
        )


def analyze_query_overlap(file_path: str | Path) -> None:
    """Check whether query IDs or query texts overlap across splits."""
    inspector = ParquetInspector(file_path)

    table = inspector.read_columns(["query_id", "query", "split"])

    train = table.filter(
        pc.equal(table.column("split"), "train")
    )

    test = table.filter(
        pc.equal(table.column("split"), "test")
    )

    for column in ["query_id", "query"]:
        train_queries = set(
            train.column(column).drop_null().unique().to_pylist()
        )

        test_queries = set(
            test.column(column).drop_null().unique().to_pylist()
        )

        overlap = train_queries.intersection(test_queries)

        print(f"\nColumn: {column}")
        print(f"Unique training values: {len(train_queries):,}")
        print(f"Unique test values: {len(test_queries):,}")
        print(f"Overlapping values: {len(overlap):,}")


def validate_product_references(
    examples_path: str | Path,
    products_path: str | Path
) -> None:
    """Validate example product references against the product catalog."""
    columns = ["product_id", "product_locale"]

    examples = ParquetInspector(examples_path).read_columns(columns)
    products = ParquetInspector(products_path).read_columns(columns)

    example_keys = examples.to_pandas()
    product_keys = products.to_pandas()

    duplicate_catalog_rows = product_keys.duplicated(
        subset=columns
    ).sum()

    null_example_keys = example_keys.isna().any(axis=1).sum()
    null_catalog_keys = product_keys.isna().any(axis=1).sum()

    unique_products = product_keys.dropna().drop_duplicates()

    joined = example_keys.merge(
        unique_products,
        on=columns,
        how="left",
        indicator=True,
        validate="many_to_one"
    )

    matched = (joined["_merge"] == "both").sum()
    unmatched = (joined["_merge"] == "left_only").sum()

    print(f"Total example references: {len(example_keys):,}")
    print(f"Matched references: {matched:,}")
    print(f"Unmatched references: {unmatched:,}")
    print(f"Duplicate catalog keys: {duplicate_catalog_rows:,}")
    print(f"Null example keys: {null_example_keys:,}")
    print(f"Null catalog keys: {null_catalog_keys:,}")


if __name__ == "__main__":
    base_path = Path("data/raw/esci-data/shopping_queries_dataset")

    examples_path = base_path / "shopping_queries_dataset_examples.parquet"
    products_path = base_path / "shopping_queries_dataset_products.parquet"

    print("\n========= Examples Dataset =========")
    inspect_parquet(examples_path)

    print("\n========= Products Dataset =========")
    inspect_parquet(products_path)

    print("\n========= Relevance Label Distribution =========")
    analyze_relevance_distribution(examples_path)

    print("\n========= Split Distribution =========")
    analyze_split_distribution(examples_path)

    print("\n========= Examples Locale Distribution =========")
    analyze_locale_distribution(examples_path)

    print("\n========= Products Locale Distribution =========")
    analyze_locale_distribution(products_path)

    print("\n========= Unique Counts =========")
    analyze_unique_counts(examples_path, products_path)

    print("\n========= Relevance Distribution by Split =========")
    analyze_relevance_by_split(examples_path)

    print("\n========= Missing Product Attributes =========")
    analyze_missing_attributes(products_path)

    print("\n========= Query Overlap =========")
    analyze_query_overlap(examples_path)

    print("\n========= Product Reference Validation =========")
    validate_product_references(examples_path, products_path)