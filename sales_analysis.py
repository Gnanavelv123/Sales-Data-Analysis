
# ============================================================
# SALES DATA ANALYSIS USING PYTHON
# MODULE 02 - WEEK 2 INTERNSHIP PROJECT
# Dataset: Kaggle Sample Superstore
# ============================================================

from pathlib import Path
import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Optional: Set this to a CSV filename to analyze only that file.
# Example: SELECTED_FILE = "Sample - Superstore.csv"
SELECTED_FILE = None

print("=" * 65)
print("             SALES DATA ANALYSIS SYSTEM")
print("=" * 65)


# ============================================================
# 2. COLUMN NAME STANDARDIZATION
# ============================================================

def normalize_column_name(column):

    column = str(column).replace("\ufeff", "").strip().lower()

    return re.sub(r"[^a-z0-9]", "", column)


COLUMN_ALIASES = {

    "orderdate": "Order Date",
    "date": "Order Date",

    "productname": "Product",
    "product": "Product",

    "city": "City",

    "category": "Category",

    "subcategory": "Sub-Category",

    "sales": "Sales",
    "revenue": "Sales",

    "quantity": "Quantity",
    "qty": "Quantity",

    "profit": "Profit",

    "discount": "Discount",

    "orderid": "Order ID",

    "customerid": "Customer ID",

    "region": "Region",

    "state": "State",

    "segment": "Segment"
}


def standardize_columns(df):

    rename_columns = {}

    for column in df.columns:

        normalized = normalize_column_name(column)

        if normalized in COLUMN_ALIASES:

            rename_columns[column] = COLUMN_ALIASES[normalized]

    return df.rename(columns=rename_columns)


# ============================================================
# 3. IMPORT AND COMBINE CSV FILES
# ============================================================

def load_sales_data():

    if SELECTED_FILE:

        files = [DATA_DIR / SELECTED_FILE]

    else:

        files = sorted(DATA_DIR.glob("*.csv"))

    files = [file for file in files if file.is_file()]

    if not files:

        raise FileNotFoundError(
            "No CSV files found. Place your dataset inside the data folder."
        )

    datasets = []

    for file in files:

        print(f"\nLoading dataset: {file.name}")

        try:

            df = pd.read_csv(file, encoding="utf-8-sig")

        except UnicodeDecodeError:

            df = pd.read_csv(file, encoding="latin1")

        df = standardize_columns(df)

        df["Source File"] = file.name

        datasets.append(df)

    combined_data = pd.concat(
        datasets,
        ignore_index=True,
        sort=False
    )

    print("\nCSV files combined successfully.")

    print("Total imported records:", len(combined_data))

    return combined_data


# ============================================================
# 4. DATA CLEANING AND PREPROCESSING
# ============================================================

def clean_sales_data(df):

    print("\n" + "=" * 65)
    print("                    DATA CLEANING")
    print("=" * 65)

    df = df.copy()

    original_rows = len(df)

    # Remove exact duplicate records
    df = df.drop_duplicates()

    duplicate_count = original_rows - len(df)

    print("Duplicate records removed:", duplicate_count)

    # Check required columns
    required_columns = [
        "Order Date",
        "Product",
        "City",
        "Sales"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Required columns missing: {missing_columns}"
        )

    # Standardize text fields
    text_columns = [
        "Product",
        "City",
        "Category",
        "Sub-Category",
        "Region",
        "State",
        "Segment"
    ]

    for column in text_columns:

        if column in df.columns:

            df[column] = (
                df[column]
                .astype("string")
                .str.strip()
                .replace("", pd.NA)
            )

    # Convert date column
    df["Order Date"] = pd.to_datetime(
        df["Order Date"],
        errors="coerce"
    )

    # Convert numeric columns
    numeric_columns = [
        "Sales",
        "Quantity",
        "Profit",
        "Discount"
    ]

    for column in numeric_columns:

        if column in df.columns:

            df[column] = pd.to_numeric(
                df[column].astype("string").str.replace(
                    r"[$,]", "", regex=True
                ),
                errors="coerce"
            )

    # Fill missing sales only when unit price is available
    if df["Sales"].isna().any():

        if "Unit Price" in df.columns and "Quantity" in df.columns:

            df["Sales"] = df["Sales"].fillna(
                df["Unit Price"] * df["Quantity"]
            )

    # Fill missing category information
    for column in text_columns:

        if column in df.columns:

            df[column] = df[column].fillna("Unknown")

    # Remove records missing essential information
    df = df.dropna(
        subset=[
            "Order Date",
            "Product",
            "City",
            "Sales"
        ]
    ).copy()

    # Clean quantity
    if "Quantity" in df.columns:

        df["Quantity"] = df["Quantity"].fillna(
            df["Quantity"].median()
        )

        df = df[df["Quantity"] > 0].copy()

    else:

        raise ValueError(
            "Quantity column is required for product quantity analysis."
        )

    # Profit is optional
    has_profit = (
        "Profit" in df.columns
        and df["Profit"].notna().any()
    )

    # Create useful date columns
    df["Year"] = df["Order Date"].dt.year

    df["Month"] = df["Order Date"].dt.to_period("M")

    df["Month Name"] = df["Order Date"].dt.strftime("%B")

    # Profit margin, if available
    if has_profit:

        df["Profit Margin (%)"] = np.where(
            df["Sales"] != 0,
            (df["Profit"] / df["Sales"]) * 100,
            np.nan
        )

    print("Rows before cleaning:", original_rows)

    print("Rows after cleaning:", len(df))

    print("Rows removed:", original_rows - len(df))

    print("\nMissing values after cleaning:")

    print(df.isnull().sum())

    print("\nData cleaning completed successfully.")

    return df, has_profit


# ============================================================
# 5. MONTHLY SALES ANALYSIS
# ============================================================

def analyze_monthly_sales(df):

    monthly_sales = df.groupby(
        "Month"
    ).agg(
        Total_Sales=("Sales", "sum"),
        Total_Quantity=("Quantity", "sum")
    )

    if "Profit" in df.columns:

        monthly_sales["Total_Profit"] = df.groupby(
            "Month"
        )["Profit"].sum()

    monthly_sales.index = (
        monthly_sales.index.astype(str)
    )

    print("\nMONTHLY SALES ANALYSIS")

    print(monthly_sales)

    return monthly_sales


# ============================================================
# 6. PRODUCT PERFORMANCE ANALYSIS
# ============================================================

def analyze_products(df):

    product_sales = df.groupby(
        "Product"
    ).agg(
        Total_Quantity=("Quantity", "sum"),
        Total_Sales=("Sales", "sum")
    )

    if "Profit" in df.columns:

        product_sales["Total_Profit"] = df.groupby(
            "Product"
        )["Profit"].sum()

    product_sales = product_sales.sort_values(
        by="Total_Sales",
        ascending=False
    )

    print("\nTOP 10 PRODUCTS BY REVENUE")

    print(product_sales.head(10))

    print("\nTOP 10 PRODUCTS BY QUANTITY SOLD")

    print(
        product_sales.sort_values(
            "Total_Quantity",
            ascending=False
        ).head(10)
    )

    return product_sales


# ============================================================
# 7. CITY-WISE SALES ANALYSIS
# ============================================================

def analyze_city_sales(df):

    city_sales = df.groupby(
        "City"
    ).agg(
        Total_Quantity=("Quantity", "sum"),
        Total_Sales=("Sales", "sum")
    )

    if "Profit" in df.columns:

        city_sales["Total_Profit"] = df.groupby(
            "City"
        )["Profit"].sum()

    city_sales = city_sales.sort_values(
        by="Total_Sales",
        ascending=False
    )

    print("\nTOP 10 CITIES BY SALES")

    print(city_sales.head(10))

    return city_sales


# ============================================================
# 8. CATEGORY ANALYSIS
# ============================================================

def analyze_categories(df):

    category_sales = df.groupby(
        "Category"
    ).agg(
        Total_Quantity=("Quantity", "sum"),
        Total_Sales=("Sales", "sum")
    )

    if "Profit" in df.columns:

        category_sales["Total_Profit"] = df.groupby(
            "Category"
        )["Profit"].sum()

    category_sales = category_sales.sort_values(
        by="Total_Sales",
        ascending=False
    )

    print("\nCATEGORY PERFORMANCE")

    print(category_sales)

    return category_sales


# ============================================================
# 9. PROFIT ANALYSIS
# ============================================================

def analyze_profit(df):

    if "Profit" not in df.columns:

        return None

    profit_analysis = df.groupby(
        "Category"
    )["Profit"].sum().sort_values(
        ascending=False
    )

    print("\nCATEGORY-WISE PROFIT")

    print(profit_analysis)

    return profit_analysis


# ============================================================
# 10. CREATE DATA VISUALIZATIONS
# ============================================================

def create_charts(
    monthly_sales,
    product_sales,
    city_sales,
    category_sales,
    profit_analysis
):

    print("\nGenerating charts...")

    # Chart 1: Monthly Sales Trend

    plt.figure(figsize=(12, 6))

    plt.plot(
        monthly_sales.index,
        monthly_sales["Total_Sales"],
        marker="o",
        linewidth=2
    )

    plt.title("Monthly Sales Trend")

    plt.xlabel("Month")

    plt.ylabel("Sales Revenue")

    plt.xticks(rotation=45)

    plt.grid(True, alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "monthly_sales_trend.png",
        dpi=300
    )

    plt.close()

    # Chart 2: Top 10 Products

    plt.figure(figsize=(12, 6))

    top_products = product_sales.head(10).sort_values(
        "Total_Sales"
    )

    plt.barh(
        top_products.index,
        top_products["Total_Sales"]
    )

    plt.title("Top 10 Products by Revenue")

    plt.xlabel("Total Sales")

    plt.ylabel("Product")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "top_products.png",
        dpi=300
    )

    plt.close()

    # Chart 3: Top 10 Cities

    plt.figure(figsize=(12, 6))

    top_cities = city_sales.head(10).sort_values(
        "Total_Sales"
    )

    plt.barh(
        top_cities.index,
        top_cities["Total_Sales"]
    )

    plt.title("Top 10 Cities by Sales")

    plt.xlabel("Total Sales")

    plt.ylabel("City")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "city_sales.png",
        dpi=300
    )

    plt.close()

    # Chart 4: Category Revenue Distribution

    plt.figure(figsize=(9, 7))

    category_sales["Total_Sales"].plot(
        kind="pie",
        autopct="%1.1f%%",
        startangle=90
    )

    plt.title("Category-wise Sales Distribution")

    plt.ylabel("")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "category_sales.png",
        dpi=300
    )

    plt.close()

    # Chart 5: Monthly Profit Trend

    if "Total_Profit" in monthly_sales.columns:

        plt.figure(figsize=(12, 6))

        plt.plot(
            monthly_sales.index,
            monthly_sales["Total_Profit"],
            marker="o",
            linewidth=2
        )

        plt.axhline(0, linewidth=1)

        plt.title("Monthly Profit Trend")

        plt.xlabel("Month")

        plt.ylabel("Profit")

        plt.xticks(rotation=45)

        plt.grid(True, alpha=0.3)

        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR / "monthly_profit_trend.png",
            dpi=300
        )

        plt.close()

    # Chart 6: Category Profit

    if profit_analysis is not None:

        plt.figure(figsize=(10, 6))

        profit_analysis.sort_values().plot(
            kind="bar"
        )

        plt.title("Category-wise Profit Analysis")

        plt.xlabel("Category")

        plt.ylabel("Profit")

        plt.xticks(rotation=30)

        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR / "category_profit.png",
            dpi=300
        )

        plt.close()

    print("Charts generated successfully.")


# ============================================================
# 11. GENERATE BUSINESS INSIGHTS
# ============================================================

def generate_business_insights(
    df,
    monthly_sales,
    product_sales,
    city_sales,
    category_sales
):

    total_sales = df["Sales"].sum()

    total_quantity = df["Quantity"].sum()

    total_transactions = (
        df["Order ID"].nunique()
        if "Order ID" in df.columns
        else len(df)
    )

    average_transaction_value = (
        total_sales / total_transactions
        if total_transactions else 0
    )

    best_product = product_sales[
        "Total_Sales"
    ].idxmax()

    best_city = city_sales[
        "Total_Sales"
    ].idxmax()

    best_category = category_sales[
        "Total_Sales"
    ].idxmax()

    best_month = monthly_sales[
        "Total_Sales"
    ].idxmax()

    insights = [

        "SALES DATA ANALYSIS - BUSINESS INSIGHTS",

        "=" * 55,

        f"Total Revenue: {total_sales:,.2f}",

        f"Total Quantity Sold: {total_quantity:,.0f}",

        f"Total Transactions: {total_transactions:,}",

        f"Average Transaction Value: {average_transaction_value:,.2f}",

        "-" * 55,

        f"Best Performing Product: {best_product}",

        f"Best Performing City: {best_city}",

        f"Best Performing Category: {best_category}",

        f"Highest Sales Month: {best_month}",

        "-" * 55
    ]

    if "Profit" in df.columns:

        total_profit = df["Profit"].sum()

        profit_margin = (
            total_profit / total_sales * 100
            if total_sales != 0 else 0
        )

        loss_records = int((df["Profit"] < 0).sum())

        insights.extend([

            f"Total Profit: {total_profit:,.2f}",

            f"Overall Profit Margin: {profit_margin:.2f}%",

            f"Loss-making Records: {loss_records:,}",

            f"Most Profitable Category: {df.groupby('Category')['Profit'].sum().idxmax()}"

        ])

    insights.append("=" * 55)

    report = "\n".join(insights)

    print("\n" + report)

    with open(
        OUTPUT_DIR / "business_insights.txt",
        "w",
        encoding="utf-8"
    ) as file:

        file.write(report)

    return report


# ============================================================
# 12. EXPORT ANALYSIS RESULTS
# ============================================================

def export_results(
    df,
    monthly_sales,
    product_sales,
    city_sales,
    category_sales
):

    df.to_csv(
        OUTPUT_DIR / "cleaned_sales_data.csv",
        index=False
    )

    monthly_sales.to_csv(
        OUTPUT_DIR / "monthly_sales_summary.csv"
    )

    product_sales.to_csv(
        OUTPUT_DIR / "product_sales_summary.csv"
    )

    city_sales.to_csv(
        OUTPUT_DIR / "city_sales_summary.csv"
    )

    category_sales.to_csv(
        OUTPUT_DIR / "category_sales_summary.csv"
    )

    print("\nAll analysis reports exported successfully.")


# ============================================================
# 13. MAIN PROGRAM
# ============================================================

def main():

    try:

        # Load data
        raw_data = load_sales_data()

        print("\nOriginal dataset preview:")

        print(raw_data.head())

        # Clean data
        cleaned_data, has_profit = clean_sales_data(
            raw_data
        )

        print("\nCleaned dataset preview:")

        print(cleaned_data.head())

        # Perform analysis
        monthly_sales = analyze_monthly_sales(
            cleaned_data
        )

        product_sales = analyze_products(
            cleaned_data
        )

        city_sales = analyze_city_sales(
            cleaned_data
        )

        category_sales = analyze_categories(
            cleaned_data
        )

        profit_analysis = analyze_profit(
            cleaned_data
        )

        # Create charts
        create_charts(
            monthly_sales,
            product_sales,
            city_sales,
            category_sales,
            profit_analysis
        )

        # Generate business insights
        generate_business_insights(
            cleaned_data,
            monthly_sales,
            product_sales,
            city_sales,
            category_sales
        )

        # Export results
        export_results(
            cleaned_data,
            monthly_sales,
            product_sales,
            city_sales,
            category_sales
        )

        print("\n" + "=" * 65)

        print("         PROJECT COMPLETED SUCCESSFULLY!")

        print("         Check the outputs folder.")

        print("=" * 65)

    except (FileNotFoundError, ValueError, OSError) as error:

        print("\nPROJECT ERROR:", error)


# ============================================================
# APPLICATION ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()
