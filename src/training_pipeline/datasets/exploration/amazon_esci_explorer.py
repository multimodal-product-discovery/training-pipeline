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
    """Analyze query overlap across training and test splits."""
    inspector = ParquetInspector(file_path)

    # Load only the columns required for query overlap analysis.
    df = inspector.read_columns(
        ["query_id", "query", "split", "product_locale"]
    ).to_pandas()

    # Separate examples into their original train and test partitions.
    train = df[df["split"] == "train"]
    test = df[df["split"] == "test"]

    # Check overlap using both query identifiers and raw query texts.
    for column in ["query_id", "query"]:
        train_values = set(train[column].dropna())
        test_values = set(test[column].dropna())

        # Identify values present in both partitions.
        overlap = train_values & test_values

        print(f"\nColumn: {column}")
        print(f"Unique training values: {len(train_values):,}")
        print(f"Unique test values: {len(test_values):,}")
        print(f"Overlapping values: {len(overlap):,}")

        if column == "query_id":
            print(f"Overlapping query IDs: {overlap}")

    # Check query text overlap independently for each marketplace.
    for locale in sorted(df["product_locale"].dropna().unique()):
        train_locale = train[train["product_locale"] == locale]
        test_locale = test[test["product_locale"] == locale]

        train_queries = set(train_locale["query"].dropna())
        test_queries = set(test_locale["query"].dropna())

        overlap = train_queries & test_queries

        # Count training records affected by overlapping queries.
        affected_rows = train_locale["query"].isin(overlap).sum()

        print(f"\nLocale: {locale}")
        print(f"Overlapping query texts: {len(overlap):,}")
        print(f"Affected training rows: {affected_rows:,}")


def analyze_duplicate_examples(file_path: str | Path) -> None:
    """Identify duplicate query-product pairs and conflicting labels."""
    inspector = ParquetInspector(file_path)

    columns = [
        "query",
        "product_id",
        "product_locale",
        "esci_label",
        "split"
    ]

    df = inspector.read_columns(columns).to_pandas()

    # Define a query-product pair within a specific marketplace.
    pair_columns = [
        "query",
        "product_id",
        "product_locale"
    ]

    # Count redundant rows with identical pairs, labels and splits.
    duplicate_rows = df.duplicated(
        subset=pair_columns + ["esci_label", "split"]
    ).sum()

    # Group records representing the same query-product pair.
    grouped = df.groupby(pair_columns, dropna=False)

    # Count distinct relevance labels and splits for each pair.
    label_counts = grouped["esci_label"].nunique()
    split_counts = grouped["split"].nunique()

    # Identify pairs assigned more than one relevance label.
    conflicting_pairs = (label_counts > 1).sum()

    # Identify identical pairs appearing in both train and test.
    cross_split_pairs = (split_counts > 1).sum()

    print(f"Total examples: {len(df):,}")
    print(f"Duplicate labeled rows within splits: {duplicate_rows:,}")
    print(f"Pairs with conflicting labels: {conflicting_pairs:,}")
    print(f"Pairs appearing in multiple splits: {cross_split_pairs:,}")


def print_text_length_statistics(values) -> None:
    """Display character and whitespace-separated word length statistics."""

    # Exclude missing text values from length calculations.
    values = values.dropna()

    # Calculate the number of characters in each text value.
    character_lengths = values.str.len()

    # Estimate word counts using whitespace-based splitting.
    # These are not transformer token counts.
    word_lengths = values.str.split().str.len()

    # Calculate descriptive statistics for both length measurements.
    for name, lengths in [
        ("Characters", character_lengths),
        ("Words", word_lengths)
    ]:
        print(f"\n{name}:")

        # Include percentiles to understand the distribution
        # and identify unusually long text values.
        print(lengths.describe(
            percentiles=[0.50, 0.90, 0.95, 0.99]
        ).to_string())


def analyze_text_lengths(
    examples_path: str | Path,
    products_path: str | Path
) -> None:
    """Analyze text lengths for queries and product attributes."""
    examples = ParquetInspector(examples_path)
    products = ParquetInspector(products_path)

    # Extract unique query texts so frequently repeated queries
    # do not disproportionately influence length statistics.
    queries = examples.read_columns(
        ["query"]
    ).column("query").unique().to_pandas()

    print("\nQuery Text")
    print_text_length_statistics(queries)

    # Identify product attributes that may be used as model inputs.
    columns = [
        "product_title",
        "product_description",
        "product_bullet_point"
    ]

    # Analyze each attribute independently to understand its length.
    for column in columns:
        values = products.read_columns(
            [column]
        ).column(column).to_pandas()

        print(f"\n{column}")
        print_text_length_statistics(values)


def analyze_products_per_query(file_path: str | Path) -> None:
    """Analyze candidate and exact-match product counts per query."""
    inspector = ParquetInspector(file_path)

    columns = [
        "query_id",
        "product_id",
        "product_locale",
        "esci_label",
        "split"
    ]

    df = inspector.read_columns(columns).to_pandas()

    # Restrict the analysis to training examples.
    train = df[df["split"] == "train"].copy()

    # Group queries within their respective marketplaces.
    group_columns = ["query_id", "product_locale"]

    # Count distinct candidate products associated with each query.
    product_counts = (
        train.groupby(group_columns)["product_id"].nunique()
    )

    # Count distinct products labeled Exact (E) for each query.
    # Include queries without exact matches by assigning a count of zero.
    exact_counts = (
        train[train["esci_label"] == "E"]
        .groupby(group_columns)["product_id"]
        .nunique()
        .reindex(product_counts.index, fill_value=0)
    )

    # Analyze the distribution of candidate products per query.
    print("\nUnique candidate products per training query:")

    print(product_counts.describe(
        percentiles=[0.50, 0.90, 0.95, 0.99]
    ).to_string())

    # Analyze the distribution of exact-match products per query.
    print("\nUnique exact-match products per training query:")

    print(exact_counts.describe(
        percentiles=[0.50, 0.90, 0.95, 0.99]
    ).to_string())

    # Identify queries that may require special handling
    # when constructing positive training samples.
    print(
        f"\nQueries without exact matches: "
        f"{(exact_counts == 0).sum():,}"
    )


def analyze_relevance_by_locale(file_path: str | Path) -> None:
    """Display relevance distributions by marketplace and split."""
    inspector = ParquetInspector(file_path)

    df = inspector.read_columns(
        ["product_locale", "split", "esci_label"]
    ).to_pandas()

    # Analyze each marketplace independently.
    for locale in sorted(df["product_locale"].dropna().unique()):
        locale_df = df[df["product_locale"] == locale]

        print(f"\nLocale: {locale}")
        print(f"Total examples: {len(locale_df):,}")

        # Calculate relevance distributions separately
        # for training and test partitions.
        for split in ["train", "test"]:
            split_df = locale_df[locale_df["split"] == split]

            print(f"\nSplit: {split}")
            print(f"Total examples: {len(split_df):,}")

            # Count occurrences of each relevance label,
            # including missing labels if present.
            distribution = (
                split_df["esci_label"]
                .value_counts(dropna=False)
                .to_dict()
            )

            # Display absolute counts and relative percentages.
            print_distribution(distribution)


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

    # Identify redundant examples and inconsistent relevance labels.
    print("\n========= Duplicate Examples =========")
    analyze_duplicate_examples(examples_path)

    # Understand text lengths before selecting tokenizer limits.
    print("\n========= Text Length Statistics =========")
    analyze_text_lengths(examples_path, products_path)

    # Understand candidate and positive sample availability.
    print("\n========= Products Per Query =========")
    analyze_products_per_query(examples_path)

    # Understand training and evaluation data across marketplaces.
    print("\n========= Relevance Distribution by Locale =========")
    analyze_relevance_by_locale(examples_path)