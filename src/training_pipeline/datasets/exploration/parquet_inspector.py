from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


class ParquetInspector:
    """Utility for inspecting Parquet datasets."""

    def __init__(self, file_path: str | Path):
        """Initialize the inspector with a valid Parquet file."""
        self.file_path = Path(file_path)

        if not self.file_path.is_file():
            raise FileNotFoundError(
                f"File not found: {self.file_path}"
            )

        self.parquet_file = pq.ParquetFile(self.file_path)

    def get_row_count(self) -> int:
        """Return the total number of rows."""
        return self.parquet_file.metadata.num_rows

    def get_row_group_count(self) -> int:
        """Return the total number of row groups."""
        return self.parquet_file.metadata.num_row_groups

    def get_schema(self) -> pa.Schema:
        """Return the Arrow schema of the Parquet file."""
        return self.parquet_file.schema_arrow

    def get_sample(self, num_rows: int = 5) -> pa.RecordBatch | None:
        """Return a sample containing the first N rows."""
        return next(
            self.parquet_file.iter_batches(batch_size=num_rows),
            None
        )

    def get_file_size_bytes(self) -> int:
        """Return the file size in bytes."""
        return self.file_path.stat().st_size

    def read_columns(self, columns: list[str]) -> pa.Table:
        """Read only the specified columns."""
        return self.parquet_file.read(columns=columns)

    def get_column_distribution(self, column_name: str) -> dict:
        """Return the frequency of each distinct column value."""
        table = self.read_columns([column_name])
        column = table.column(column_name)

        return {
            item["values"]: item["counts"]
            for item in column.value_counts().to_pylist()
        }

    def get_unique_count(self, column_name: str) -> int:
        """Return the number of distinct non-null column values."""
        table = self.read_columns([column_name])
        column = table.column(column_name)

        return len(column.drop_null().unique())

    def get_null_counts(self, columns: list[str]) -> dict[str, int]:
        """Return the number of null values in each specified column."""
        table = self.read_columns(columns)

        return {
            column_name: table.column(column_name).null_count
            for column_name in columns
        }