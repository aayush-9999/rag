import asyncio
import pandas as pd
import re
from pathlib import Path
from utils.logger import get_logger
from config.settings import get_settings

logger = get_logger(__name__)
settings = get_settings()



CSV_EXTENSIONS = [".csv", ".xlsx", ".xls"]

AGGREGATION_KEYWORDS = [
    "sum of", "total of", "average of", "avg of",
    "mean of", "count of", "how many", "number of",
    "max of", "min of", "maximum of", "minimum of",
    "median of", "sum all", "total all",
    "describe", "statistics", "stats of",
    "distribution of", "percentage of"
]

# These indicate specific lookup — NOT aggregation
LOOKUP_PATTERNS = [
    "what is the", "what was the", "find the",
    "show me the", "get the", "tell me the"
]

def is_aggregation_query(query: str) -> bool:
    query_lower = query.lower()
    
    # If it's a specific lookup — not aggregation
    for pattern in LOOKUP_PATTERNS:
        if query_lower.startswith(pattern):
            # Check if it's asking for a specific value not aggregate
            # "what is the sum of" → still aggregation
            # "what is the sales tax of abc" → lookup
            remaining = query_lower[len(pattern):]
            if not any(w in remaining for w in ["sum", "total", "average", "avg", "mean", "count", "max", "min"]):
                return False
    
    # Multi-word aggregation phrases only
    return any(w in query_lower for w in AGGREGATION_KEYWORDS)


async def execute_csv_query(query: str) -> str | None:
    """
    Main entry point — fully generalized.
    1. Find which CSV/Excel file user is asking about
    2. Load it
    3. Execute pandas operation
    """
    try:
        # Step 1 — find the right file
        csv_path = await _find_relevant_file(query)
        if not csv_path:
            logger.info("No CSV/Excel file found")
            return None

        logger.info(f"Using file: {csv_path.name}")

        # Step 2 — load
        df = await asyncio.to_thread(_load_file, csv_path)
        if df is None or df.empty:
            return None

        # Step 3 — execute
        result = await asyncio.to_thread(_execute_query, df, query, csv_path.name)
        return result

    except Exception as e:
        logger.error(f"CSV execution failed: {e}")
        return None


async def _find_relevant_file(query: str) -> Path | None:
    """
    Finds most relevant CSV/Excel file for the query.
    Strategy:
    1. Check if any uploaded filename is mentioned in query
    2. If multiple files — pick most recently modified
    3. If specific keywords match file content — prefer that file
    """
    upload_dir = settings.data_upload_dir
    query_lower = query.lower()

    # Get all CSV/Excel files
    all_files = []
    for ext in CSV_EXTENSIONS:
        all_files.extend(upload_dir.glob(f"*{ext}"))

    if not all_files:
        return None

    if len(all_files) == 1:
        return all_files[0]

    # Check if any filename is mentioned in query
    for f in all_files:
        # Check stem (filename without extension)
        stem = f.stem.lower().replace("_", " ").replace("-", " ")
        if any(word in query_lower for word in stem.split() if len(word) > 3):
            logger.info(f"File mentioned in query: {f.name}")
            return f

    # Check file extension hints in query
    if any(w in query_lower for w in ["xlsx", "excel", "xls", "spreadsheet"]):
        excel_files = [f for f in all_files if f.suffix in (".xlsx", ".xls")]
        if excel_files:
            return max(excel_files, key=lambda p: p.stat().st_mtime)

    if any(w in query_lower for w in ["csv"]):
        csv_files = [f for f in all_files if f.suffix == ".csv"]
        if csv_files:
            return max(csv_files, key=lambda p: p.stat().st_mtime)

    # Default — most recently uploaded file
    return max(all_files, key=lambda p: p.stat().st_mtime)


def _load_file(file_path: Path) -> pd.DataFrame | None:
    try:
        suffix = file_path.suffix.lower()
        if suffix == ".csv":
            for enc in ["utf-8", "utf-8-sig", "latin-1", "cp1252"]:
                try:
                    df = pd.read_csv(file_path, encoding=enc)
                    # Fix unnamed columns
                    df = _fix_headers(df)
                    return df
                except UnicodeDecodeError:
                    continue

        elif suffix in (".xlsx", ".xls"):
            # Try different header rows (0, 1, 2, 3)
            for header_row in [0, 1, 2, 3]:
                try:
                    df = pd.read_excel(file_path, header=header_row)
                    # Check if columns are meaningful
                    unnamed_count = sum(1 for c in df.columns if "Unnamed" in str(c))
                    if unnamed_count <= len(df.columns) // 2:
                        df = _fix_headers(df)
                        logger.info(f"Excel loaded with header_row={header_row}")
                        return df
                except Exception:
                    continue
            # Fallback — load as is
            return pd.read_excel(file_path)

        return None
    except Exception as e:
        logger.error(f"Failed to load file: {e}")
        return None


def _fix_headers(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fixes unnamed columns.
    Drops completely empty rows/columns.
    """
    # Drop fully empty rows and columns
    df = df.dropna(how="all").dropna(axis=1, how="all")
    
    # Reset index
    df = df.reset_index(drop=True)
    
    # If still has unnamed columns — use first row as header
    unnamed_count = sum(1 for c in df.columns if "Unnamed" in str(c))
    if unnamed_count > len(df.columns) // 2:
        df.columns = df.iloc[0]
        df = df[1:].reset_index(drop=True)
    
    return df

def _execute_query(df: pd.DataFrame, query: str, file_name: str) -> str:
    """
    Executes pandas operations based on query.
    Fully generalized — works for any dataset.
    """
    query_lower = query.lower()
    results = []

    # Header info
    results.append(
        f"📊 **{file_name}** — {len(df):,} rows, {len(df.columns)} columns"
    )
    results.append(f"Columns: {', '.join(df.columns.tolist())}\n")

    # Find target column from query
    target_col = _find_column(df, query_lower)

    # --- SUM ---
    if any(w in query_lower for w in ["sum", "total"]):
        if target_col:
            if pd.api.types.is_numeric_dtype(df[target_col]):
                val = df[target_col].sum()
                results.append(f"**Sum of '{target_col}':** {val:,.2f}")
            else:
                results.append(f"Column '{target_col}' is not numeric")
        else:
            numeric_cols = df.select_dtypes(include="number").columns
            if len(numeric_cols) > 0:
                results.append("**Sum of all numeric columns:**")
                for col in numeric_cols:
                    results.append(f"  {col}: {df[col].sum():,.2f}")

    # --- AVERAGE/MEAN ---
    if any(w in query_lower for w in ["average", "avg", "mean"]):
        if target_col:
            if pd.api.types.is_numeric_dtype(df[target_col]):
                val = df[target_col].mean()
                results.append(f"**Average of '{target_col}':** {val:,.2f}")
        else:
            numeric_cols = df.select_dtypes(include="number").columns
            if len(numeric_cols) > 0:
                results.append("**Average of all numeric columns:**")
                for col in numeric_cols:
                    results.append(f"  {col}: {df[col].mean():,.2f}")

    # --- COUNT ---
    if any(w in query_lower for w in ["count", "how many", "number of"]):
        if target_col:
            non_null = df[target_col].count()
            null_count = df[target_col].isnull().sum()
            results.append(
                f"**Count of '{target_col}':** {non_null:,} "
                f"(missing: {null_count})"
            )
        else:
            results.append(f"**Total rows:** {len(df):,}")
            results.append(f"**Total columns:** {len(df.columns)}")
            # Non-null counts per column
            results.append("\n**Non-null counts per column:**")
            for col in df.columns:
                results.append(f"  {col}: {df[col].count():,}")

    # --- MAX ---
    if any(w in query_lower for w in ["max", "maximum", "highest", "largest"]):
        if target_col:
            val = df[target_col].max()
            idx = df[target_col].idxmax()
            results.append(f"**Max of '{target_col}':** {val}")
            if len(df.columns) > 1:
                results.append(f"  Row: {df.iloc[idx].to_dict()}")
        else:
            numeric_cols = df.select_dtypes(include="number").columns
            results.append("**Max of all numeric columns:**")
            for col in numeric_cols:
                results.append(f"  {col}: {df[col].max()}")

    # --- MIN ---
    if any(w in query_lower for w in ["min", "minimum", "lowest", "smallest"]):
        if target_col:
            val = df[target_col].min()
            results.append(f"**Min of '{target_col}':** {val}")
        else:
            numeric_cols = df.select_dtypes(include="number").columns
            results.append("**Min of all numeric columns:**")
            for col in numeric_cols:
                results.append(f"  {col}: {df[col].min()}")

    # --- MEDIAN ---
    if "median" in query_lower:
        if target_col and pd.api.types.is_numeric_dtype(df[target_col]):
            val = df[target_col].median()
            results.append(f"**Median of '{target_col}':** {val:,.2f}")
        else:
            numeric_cols = df.select_dtypes(include="number").columns
            results.append("**Median of all numeric columns:**")
            for col in numeric_cols:
                results.append(f"  {col}: {df[col].median():,.2f}")

    # --- DISTRIBUTION/PERCENTAGE ---
    if any(w in query_lower for w in ["distribution", "percentage", "percent", "ratio"]):
        if target_col:
            counts = df[target_col].value_counts()
            percentages = df[target_col].value_counts(normalize=True) * 100
            results.append(f"**Distribution of '{target_col}':**")
            for val, count in counts.head(15).items():
                pct = percentages[val]
                results.append(f"  {val}: {count:,} ({pct:.1f}%)")

    # --- DESCRIBE/STATS ---
    if any(w in query_lower for w in ["describe", "statistics", "stats", "summary"]):
        if target_col and pd.api.types.is_numeric_dtype(df[target_col]):
            desc = df[target_col].describe()
            results.append(f"**Statistics for '{target_col}':**")
            for stat, val in desc.items():
                results.append(f"  {stat}: {val:,.2f}")
        else:
            numeric_cols = df.select_dtypes(include="number").columns
            if len(numeric_cols) > 0:
                results.append("**Dataset Statistics:**")
                desc = df[numeric_cols].describe().round(2)
                results.append(desc.to_string())

    # --- GROUP BY ---
    if any(w in query_lower for w in ["group by", "per", "by each", "for each"]):
        group_col = _find_group_column(df, query_lower, target_col)
        if group_col and target_col and group_col != target_col:
            if pd.api.types.is_numeric_dtype(df[target_col]):
                grouped = df.groupby(group_col)[target_col].sum().sort_values(ascending=False)
                results.append(f"**'{target_col}' grouped by '{group_col}':**")
                for key, val in grouped.head(15).items():
                    results.append(f"  {key}: {val:,.2f}")

    # --- Fallback — basic stats if nothing matched ---
    if len(results) <= 2:
        numeric_cols = df.select_dtypes(include="number").columns
        results.append("**Basic Statistics:**")
        for col in numeric_cols[:8]:
            results.append(
                f"  {col}: sum={df[col].sum():,.1f}, "
                f"mean={df[col].mean():,.1f}, "
                f"min={df[col].min()}, "
                f"max={df[col].max()}"
            )

    return "\n".join(results)


def _find_column(df: pd.DataFrame, query_lower: str) -> str | None:
    """
    Finds most relevant column from query.
    Generalized — works for any column name.
    """
    # Exact match (case insensitive)
    for col in df.columns:
        if col.lower() in query_lower:
            return col

    # Word by word match
    for col in df.columns:
        col_words = re.findall(r'\w+', col.lower())
        for word in col_words:
            if len(word) > 2 and word in query_lower:
                return col

    # Fuzzy — check if query words are in column name
    query_words = re.findall(r'\w+', query_lower)
    for word in query_words:
        if len(word) > 3:
            for col in df.columns:
                if word in col.lower():
                    return col

    return None


def _find_group_column(
    df: pd.DataFrame,
    query_lower: str,
    exclude_col: str = None
) -> str | None:
    """
    Finds groupby column from query.
    Looks for categorical columns mentioned in query.
    """
    # Check each column
    for col in df.columns:
        if col == exclude_col:
            continue
        if col.lower() in query_lower:
            # Prefer categorical columns for groupby
            if not pd.api.types.is_numeric_dtype(df[col]):
                return col

    # Fallback — any categorical column
    for col in df.columns:
        if col == exclude_col:
            continue
        if not pd.api.types.is_numeric_dtype(df[col]):
            return col

    return None
