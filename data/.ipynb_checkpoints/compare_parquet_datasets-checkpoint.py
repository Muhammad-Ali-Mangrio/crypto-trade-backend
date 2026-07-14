import os
import pandas as pd
import hashlib
import json

# === CONFIGURE YOUR PATHS HERE ===
folder1 = r"F:\Crypred1\1"
folder2 = r"F:\Crypred1\2new"
output_json = r"F:\Crypred1\dataset_comparison_report.json"
output_csv = r"F:\Crypred1\dataset_comparison_report.csv"

# === FUNCTIONS ===
def file_checksum(df):
    """Generate a quick checksum for dataframe content."""
    return hashlib.md5(pd.util.hash_pandas_object(df, index=True).values).hexdigest()

def summarize_parquet(path):
    df = pd.read_parquet(path)
    info = {
        "rows": len(df),
        "columns": list(df.columns),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "checksum": file_checksum(df)
    }
    # Detect time/date column
    tcol = next((c for c in df.columns if "time" in c.lower() or "date" in c.lower()), None)
    if tcol:
        info["time_range"] = (df[tcol].min(), df[tcol].max())
    else:
        info["time_range"] = None
    return info

def compare_datasets(folder1, folder2):
    results = []
    for root, _, files in os.walk(folder1):
        for f in files:
            if f.endswith(".parquet"):
                rel = os.path.relpath(os.path.join(root, f), folder1)
                path1 = os.path.join(folder1, rel)
                path2 = os.path.join(folder2, rel)

                if not os.path.exists(path2):
                    results.append({
                        "file": rel,
                        "status": "Missing in dataset 2"
                    })
                    continue

                print(f"Comparing {rel}...")
                s1, s2 = summarize_parquet(path1), summarize_parquet(path2)

                results.append({
                    "file": rel,
                    "rows_equal": s1["rows"] == s2["rows"],
                    "columns_equal": s1["columns"] == s2["columns"],
                    "schema_equal": s1["dtypes"] == s2["dtypes"],
                    "time_range_equal": s1["time_range"] == s2["time_range"],
                    "data_equal": s1["checksum"] == s2["checksum"],
                    "rows_dataset1": s1["rows"],
                    "rows_dataset2": s2["rows"],
                    "columns_count": len(s1["columns"]),
                    "time_range_dataset1": s1["time_range"],
                    "time_range_dataset2": s2["time_range"]
                })
    return results

# === RUN COMPARISON ===
print(f"\nComparing datasets:\n  1️⃣ {folder1}\n  2️⃣ {folder2}\n")
comparison_results = compare_datasets(folder1, folder2)

# === SAVE REPORTS ===
print("\nSaving reports...")
pd.DataFrame(comparison_results).to_csv(output_csv, index=False)
with open(output_json, "w", encoding="utf-8") as f:
    json.dump(comparison_results, f, indent=4)

print(f"\n✅ Comparison complete!")
print(f"📄 JSON report: {output_json}")
print(f"📊 CSV report: {output_csv}")
