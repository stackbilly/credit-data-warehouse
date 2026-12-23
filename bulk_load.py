
from pathlib import Path
from decimal import Decimal, InvalidOperation
from datetime import datetime
import csv
import json
import os
import re

import pandas as pd
import oracledb
from dotenv import load_dotenv


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "raw"
LOG_DIR = BASE_DIR / "logs"
REJECT_DIR = LOG_DIR / "rejects"

CHUNK_SIZE = 10_000

# Only load into empty tables by default.
ALLOW_NONEMPTY_TABLES = False

# DATASETS = [
#     {
#         "file": "application_train.csv",
#         "table": "STG_APPLICATION_TRAIN",
#     },
#     {
#         "file": "bureau.csv",
#         "table": "STG_BUREAU",
#     },
#     {
#         "file": "installments_payments.csv",
#         "table": "STG_INSTALLMENTS_PAYMENTS",
#     },
# ]


DATASETS = [
    {
        "file": "application_test.csv",
        "table": "STG_APPLICATION_TEST",
    },
    {
        "file": "bureau_balance.csv",
        "table": "STG_BUREAU_BALANCE",
    },
    {
        "file": "previous_application.csv",
        "table": "STG_PREVIOUS_APPLICATION",
    },
    {
        "file": "POS_CASH_balance.csv",
        "table": "STG_POS_CASH_BALANCE",
    },
    {
        "file": "credit_card_balance.csv",
        "table": "STG_CREDIT_CARD_BALANCE",
    },
]


# ---------------------------------------------------------
# DIRECTORIES AND CONNECTION
# ---------------------------------------------------------

LOG_DIR.mkdir(parents=True, exist_ok=True)
REJECT_DIR.mkdir(parents=True, exist_ok=True)


def get_connection():
    return oracledb.connect(
        user=os.getenv("ORACLE_USER"),
        password=os.getenv("ORACLE_PASSWORD"),
        dsn=(
            f"{os.getenv('ORACLE_HOST', 'localhost')}:"
            f"{os.getenv('ORACLE_PORT', '1521')}/"
            f"{os.getenv('ORACLE_SERVICE')}"
        ),
    )


# ---------------------------------------------------------
# ORACLE METADATA
# ---------------------------------------------------------

def get_table_metadata(cursor, table_name):
    """
    Return Oracle column names and data types in table order.
    """

    if not re.fullmatch(r"[A-Z][A-Z0-9_]*", table_name):
        raise ValueError(f"Invalid table name: {table_name}")

    cursor.execute(
        """
        SELECT COLUMN_NAME, DATA_TYPE
        FROM USER_TAB_COLUMNS
        WHERE TABLE_NAME = :table_name
        ORDER BY COLUMN_ID
        """,
        table_name=table_name,
    )

    metadata = cursor.fetchall()

    if not metadata:
        raise ValueError(
            f"Table {table_name} does not exist in the STAGING schema."
        )

    return metadata


def validate_columns(csv_columns, oracle_metadata, table_name):
    """
    Ensure CSV headers and Oracle table columns match.
    """

    csv_columns = [str(col).strip().upper() for col in csv_columns]
    oracle_columns = [column for column, _ in oracle_metadata]

    missing = set(oracle_columns) - set(csv_columns)
    extra = set(csv_columns) - set(oracle_columns)

    if missing or extra:
        raise ValueError(
            f"Column mismatch for {table_name}. "
            f"Missing from CSV: {sorted(missing)}. "
            f"Extra in CSV: {sorted(extra)}."
        )

    return oracle_columns


# ---------------------------------------------------------
# VALUE CONVERSION
# ---------------------------------------------------------

def convert_value(value, data_type):
    """
    Convert CSV strings into Python values suitable for Oracle.
    """

    if value is None or value == "":
        return None

    if data_type == "NUMBER":
        try:
            return Decimal(value)
        except InvalidOperation:
            raise ValueError(
                f"Cannot convert '{value}' into an Oracle NUMBER."
            )

    if data_type in ("VARCHAR2", "CHAR", "NVARCHAR2", "NCHAR"):
        return value

    raise ValueError(
        f"Unsupported Oracle data type: {data_type}"
    )


# ---------------------------------------------------------
# REJECT LOGGING
# ---------------------------------------------------------

def write_rejects(reject_file, rejects):
    """
    Save rejected source rows and reasons for investigation.
    """

    if not rejects:
        return

    file_exists = reject_file.exists()

    with reject_file.open(
        "a",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=["SOURCE_ROW", "ERROR_MESSAGE", "SOURCE_DATA"],
        )

        if not file_exists:
            writer.writeheader()

        writer.writerows(rejects)


# ---------------------------------------------------------
# AUDIT MANAGEMENT
# ---------------------------------------------------------

def create_batch(cursor):
    batch_id_var = cursor.var(oracledb.NUMBER)

    cursor.execute(
        """
        INSERT INTO ETL_BATCH (
            BATCH_NAME,
            SOURCE_SYSTEM,
            BATCH_STATUS
        )
        VALUES (
            :batch_name,
            'KAGGLE',
            'RUNNING'
        )
        RETURNING BATCH_ID INTO :batch_id
        """,
        batch_name=f"CREDIT_DW_LOAD_{datetime.now():%Y%m%d_%H%M%S}",
        batch_id=batch_id_var,
    )

    return int(batch_id_var.getvalue()[0])


def register_file(cursor, batch_id, filename, table_name):
    cursor.execute(
        """
        INSERT INTO SOURCE_FILE_REGISTRY (
            BATCH_ID,
            FILE_NAME,
            SOURCE_DATASET,
            TARGET_TABLE,
            FILE_FORMAT,
            IMPORT_STATUS
        )
        VALUES (
            :batch_id,
            :filename,
            'HOME_CREDIT_DEFAULT_RISK',
            :table_name,
            'CSV',
            'PENDING'
        )
        """,
        batch_id=batch_id,
        filename=filename,
        table_name=table_name,
    )


def update_file_status(
    cursor,
    batch_id,
    filename,
    record_count,
    status,
):
    cursor.execute(
        """
        UPDATE SOURCE_FILE_REGISTRY
        SET RECORD_COUNT = :record_count,
            IMPORT_STATUS = :status,
            IMPORT_DATE = SYSTIMESTAMP
        WHERE BATCH_ID = :batch_id
          AND FILE_NAME = :filename
        """,
        record_count=record_count,
        status=status,
        batch_id=batch_id,
        filename=filename,
    )


# ---------------------------------------------------------
# CSV BULK LOADER
# ---------------------------------------------------------

def load_dataset(
    connection,
    cursor,
    batch_id,
    filename,
    table_name,
):
    file_path = DATA_DIR / filename

    if not file_path.exists():
        raise FileNotFoundError(
            f"CSV file not found: {file_path}"
        )

    print("\n" + "=" * 75)
    print(f"Loading {filename} into {table_name}")

    metadata = get_table_metadata(cursor, table_name)
    oracle_columns = [column for column, _ in metadata]

    # Map Oracle column names to their data types.
    column_types = {
        column: data_type
        for column, data_type in metadata
    }

    # Prevent accidental duplicate imports.
    cursor.execute(
        f"SELECT COUNT(*) FROM {table_name}"
    )
    existing_count = cursor.fetchone()[0]

    if existing_count > 0 and not ALLOW_NONEMPTY_TABLES:
        raise RuntimeError(
            f"{table_name} already contains {existing_count} rows. "
            "Clear or intentionally manage the table before reloading."
        )

    placeholders = ", ".join(
        f":{index + 1}"
        for index in range(len(oracle_columns))
    )

    column_sql = ", ".join(oracle_columns)

    insert_sql = (
        f"INSERT INTO {table_name} "
        f"({column_sql}) VALUES ({placeholders})"
    )

    reject_file = REJECT_DIR / (
        f"{Path(filename).stem}_rejects.csv"
    )

    if reject_file.exists():
        reject_file.unlink()

    total_extracted = 0
    total_loaded = 0
    total_rejected = 0

    # Read the source file in chunks instead of loading it all into RAM.
    chunks = pd.read_csv(
        file_path,
        dtype=str,
        keep_default_na=False,
        na_filter=False,
        encoding="utf-8-sig",
        chunksize=CHUNK_SIZE,
    )

    for chunk_number, chunk in enumerate(chunks, start=1):

        chunk.columns = [
            str(column).strip().upper()
            for column in chunk.columns
        ]

        if chunk_number == 1:
            validate_columns(
                chunk.columns,
                metadata,
                table_name,
            )

        # Put the DataFrame columns in Oracle table order.
        chunk = chunk[oracle_columns]

        valid_rows = []
        source_row_numbers = []
        rejects = []

        for row_index, values in enumerate(
            chunk.itertuples(index=False, name=None)
        ):

            source_row_number = (
                total_extracted + row_index + 2
            )

            try:
                converted = tuple(
                    convert_value(value, column_types[column])
                    for column, value in zip(oracle_columns, values)
                )

                valid_rows.append(converted)
                source_row_numbers.append(source_row_number)

            except ValueError as error:
                rejects.append({
                    "SOURCE_ROW": source_row_number,
                    "ERROR_MESSAGE": str(error),
                    "SOURCE_DATA": json.dumps(
                        dict(zip(oracle_columns, values)),
                        ensure_ascii=False,
                    ),
                })

        total_extracted += len(chunk)

        # Insert valid records using Oracle array DML.
        if valid_rows:

            cursor.executemany(
                insert_sql,
                valid_rows,
                batcherrors=True,
            )

            database_errors = cursor.getbatcherrors()

            failed_offsets = {
                error.offset: error.message
                for error in database_errors
            }

            for offset, message in failed_offsets.items():
                rejects.append({
                    "SOURCE_ROW": source_row_numbers[offset],
                    "ERROR_MESSAGE": message,
                    "SOURCE_DATA": json.dumps(
                        dict(zip(
                            oracle_columns,
                            valid_rows[offset],
                        )),
                        default=str,
                        ensure_ascii=False,
                    ),
                })

            successful_inserts = (
                len(valid_rows) - len(database_errors)
            )

            total_loaded += successful_inserts
            total_rejected += len(database_errors)

        total_rejected += len(
            rejects
        ) - (
            len(database_errors)
            if valid_rows
            else 0
        )

        write_rejects(reject_file, rejects)

        # Commit each successfully processed chunk.
        connection.commit()

        print(
            f"Chunk {chunk_number}: "
            f"Extracted={len(chunk):,}, "
            f"Loaded={total_loaded:,}, "
            f"Rejected={total_rejected:,}"
        )

    status = (
        "FAILED"
        if total_loaded == 0 and total_rejected > 0
        else "SUCCESS"
        if total_rejected == 0
        else "FAILED"
    )

    update_file_status(
        cursor,
        batch_id,
        filename,
        total_extracted,
        status,
    )

    connection.commit()

    print(f"\nFinished: {filename}")
    print(f"Extracted: {total_extracted:,}")
    print(f"Loaded:    {total_loaded:,}")
    print(f"Rejected:  {total_rejected:,}")

    if total_rejected:
        print(f"Rejected rows saved to: {reject_file}")

    return total_extracted, total_loaded, total_rejected


# ---------------------------------------------------------
# MAIN ETL PROCESS
# ---------------------------------------------------------

def main():

    connection = None
    batch_id = None

    batch_extracted = 0
    batch_loaded = 0
    batch_rejected = 0
    successful_files = 0
    failed_files = 0

    try:
        connection = get_connection()
        cursor = connection.cursor()

        print("Connected to Oracle.")

        batch_id = create_batch(cursor)
        connection.commit()

        print(f"ETL Batch ID: {batch_id}")

        for dataset in DATASETS:

            filename = dataset["file"]
            table_name = dataset["table"]

            register_file(
                cursor,
                batch_id,
                filename,
                table_name,
            )
            connection.commit()

            try:
                extracted, loaded, rejected = load_dataset(
                    connection,
                    cursor,
                    batch_id,
                    filename,
                    table_name,
                )

                batch_extracted += extracted
                batch_loaded += loaded
                batch_rejected += rejected

                successful_files += 1

            except Exception as error:
                failed_files += 1

                update_file_status(
                    cursor,
                    batch_id,
                    filename,
                    0,
                    "FAILED",
                )

                connection.commit()

                print(
                    f"\nFAILED: {filename}"
                    f"\nReason: {error}"
                )

        if failed_files == 0 and batch_rejected == 0:
            batch_status = "SUCCESS"
        elif successful_files > 0 or batch_loaded > 0:
            batch_status = "PARTIAL"
        else:
            batch_status = "FAILED"

        cursor.execute(
            """
            UPDATE ETL_BATCH
            SET END_TIME = SYSTIMESTAMP,
                BATCH_STATUS = :status,
                RECORDS_EXTRACTED = :extracted,
                RECORDS_LOADED = :loaded,
                RECORDS_REJECTED = :rejected
            WHERE BATCH_ID = :batch_id
            """,
            status=batch_status,
            extracted=batch_extracted,
            loaded=batch_loaded,
            rejected=batch_rejected,
            batch_id=batch_id,
        )

        connection.commit()

        print("\n" + "=" * 75)
        print("ETL BATCH SUMMARY")
        print("=" * 75)
        print(f"Batch ID:   {batch_id}")
        print(f"Status:     {batch_status}")
        print(f"Extracted:  {batch_extracted:,}")
        print(f"Loaded:     {batch_loaded:,}")
        print(f"Rejected:   {batch_rejected:,}")
        print(f"Successful files: {successful_files}")
        print(f"Failed files:     {failed_files}")

    except Exception as error:
        if connection:
            connection.rollback()
        print(f"ETL PROCESS FAILED: {error}")

    finally:
        if connection:
            connection.close()
            print("\nOracle connection closed.")


if __name__ == "__main__":
    main()
