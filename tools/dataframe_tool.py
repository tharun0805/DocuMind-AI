import pandas as pd
import io
from loguru import logger


def load_dataframe(file_path: str, file_bytes: bytes | None = None) -> pd.DataFrame:
    extension = file_path.split(".")[-1].lower()

    if extension == "csv":
        df = pd.read_csv(io.BytesIO(file_bytes) if file_bytes is not None else file_path)
        logger.info(f"CSV loaded into DataFrame: {file_path}")

    elif extension in ["xlsx", "xls"]:
        df = pd.read_excel(io.BytesIO(file_bytes) if file_bytes is not None else file_path)
        logger.info(f"Excel loaded into DataFrame: {file_path}")

    else:
        logger.error(f"Unsupported file type for DataFrame: {extension}")
        raise ValueError(f"Unsupported file type: {extension}")

    logger.info(f"DataFrame shape: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def get_dataframe_info(df: pd.DataFrame) -> str:
    info = f"Columns: {list(df.columns)}\n"
    info += f"Shape: {df.shape[0]} rows x {df.shape[1]} columns\n"
    info += f"Data Types:\n{df.dtypes.to_string()}\n"
    info += f"\nFirst 5 rows:\n{df.head().to_string()}"
    return info
