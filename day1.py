
import os
import json
import logging
import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
RAW = BASE_DIR / "data" / "raw"
PROCESSED = BASE_DIR / "data" / "processed"
REPORTS = BASE_DIR / "reports"
CHARTS = BASE_DIR / "charts"

for folder in [RAW, PROCESSED, REPORTS, CHARTS]:
    folder.mkdir(parents=True, exist_ok=True)

logging.basicConfig(level=logging.INFO,format="%(levelname)s: %(message)s")

print("\n===================================")
print(" ENTERPRISE AI PLATFORM - DAY 1")
print(" DATA ENGINEERING AND EDA")
print("===================================\n")


def create_sample_data():

    print("Creating sample datasets...")

    customers = pd.DataFrame({
        "customer_id": range(1, 21),
        "name": [
            "Arun", "Bala", "Charan", "David", "Ethan",
            "Farhan", "Gokul", "Hari", "Irfan", "John",
            "Kiran", "Lokesh", "Manoj", "Naveen", "Om",
            "Praveen", "Rahul", "Sanjay", "Tarun", "Vijay"
        ],
        "age": [
            25, 30, 35, 28, 40, 32, 29, 45, 38, 26,
            31, 36, 42, 27, 33, 39, 24, 41, 34, 37
        ],
        "city": [
            "Coimbatore", "Chennai", "Madurai", "Salem",
            "Trichy", "Chennai", "Coimbatore", "Madurai",
            "Salem", "Trichy", "Chennai", "Coimbatore",
            "Madurai", "Salem", "Trichy", "Chennai",
            "Coimbatore", "Madurai", "Salem", "Trichy"
        ],
        "tenure_months": [
            12, 24, 36, 8, 48, 18, 30, 60, 15, 6,
            22, 40, 55, 10, 28, 44, 5, 50, 32, 38
        ],
        "join_date": pd.date_range(start="2022-01-01",periods=20,freq="30D")
    })


    customers.loc[3, "age"] = np.nan
    customers.loc[7, "city"] = np.nan
    customers = pd.concat([customers, customers.iloc[[0]]],ignore_index=True)

    sales = pd.DataFrame({
        "sale_id": range(101, 131),
        "customer_id": np.random.choice(
        range(1, 21), 30),

        "revenue": np.random.randint(1000, 15000, 30),
        "product": np.random.choice(["Laptop", "Mobile", "Tablet", "Software"],30),
        "sale_date": pd.date_range(start="2025-01-01",periods=30,freq="10D")
    })

    sales.loc[2, "revenue"] = np.nan

    employees = pd.DataFrame({
        "employee_id": range(1, 11),
        "employee_name": [
        "Employee " + str(i) for i in range(1, 11)
        ],
        "department": np.random.choice(
            ["Sales", "Support", "HR", "IT"], 10
        ),
        "salary": np.random.randint(20000, 70000, 10)
    })

    tickets = []

    categories = ["Billing", "Technical", "Delivery", "Account"]
    priorities = ["High", "Medium", "Low"]

    for i in range(1, 26):
        tickets.append({
            "ticket_id": i,
            "customer_id": np.random.randint(1, 21),
            "category": np.random.choice(categories),
            "priority": np.random.choice(priorities),
            "status": np.random.choice(
                ["Open", "Closed", "Pending"]
            )
        })

    tickets = pd.DataFrame(tickets)

    customers.to_csv(RAW / "customers.csv", index=False)
    sales.to_csv(RAW / "sales.csv", index=False)

    employees.to_excel(RAW / "employees.xlsx",index=False)

    tickets.to_json(RAW / "tickets.json",orient="records",indent=4)

    print("Sample datasets created successfully!")


class DataIngestion:

    def load_csv(self, filename):

        path = RAW / filename
        print("Loading CSV:", filename)

        return pd.read_csv(path)

    def load_excel(self, filename):

        path = RAW / filename
        print("Loading Excel:", filename)

        return pd.read_excel(path)

    def load_json(self, filename):

        path = RAW / filename
        print("Loading JSON:", filename)

        return pd.read_json(path)

    def load_all(self):

        return {
            "customers": self.load_csv("customers.csv"),
            "sales": self.load_csv("sales.csv"),
            "employees": self.load_excel("employees.xlsx"),
            "tickets": self.load_json("tickets.json")
        }


class DataCleaning:

    def clean(self, datasets):

        print("\nCleaning datasets...")

        for name, df in datasets.items():

            print("\nDataset:", name)

            before = len(df)
            df.drop_duplicates(inplace=True)
            print("Duplicates removed:", before - len(df))

            df.columns = (
                df.columns
                .str.strip()
                .str.lower()
                .str.replace(" ", "_")
            )

            for column in df.select_dtypes(include=["object"]).columns:
                
                df[column] = (df[column].astype("string").str.strip())


            numeric_columns = ["age", "tenure_months","revenue", "salary"]

            for column in numeric_columns:
                if column in df.columns:
                    df[column] = pd.to_numeric(df[column],errors="coerce")

            for column in ["join_date", "sale_date"]:
                if column in df.columns:
                    df[column] = pd.to_datetime(df[column],errors="coerce")


            for column in df.select_dtypes(include=["number"]).columns:
                df[column] = df[column].fillna(df[column].median())

            for column in df.select_dtypes(include=["object", "string"]).columns:
                df[column] = df[column].fillna("Unknown")

            datasets[name] = df

            print("Rows after cleaning:", len(df))
            print("Missing values:", df.isnull().sum().sum())

        return datasets

class APIEnrichment:

    def enrich(self, customers):

        print("\nEnriching customers through REST API...")

        api_url = os.getenv(
            "API_ENRICHMENT_URL",
            "https://jsonplaceholder.typicode.com/users"
        )

        try:

            response = requests.get(api_url,timeout=10)

            response.raise_for_status()

            api_data = response.json()

            api_df = pd.DataFrame([
                {
                    "customer_id": user["id"],
                    "api_city": user["address"]["city"],
                    "api_company": user["company"]["name"]
                }
                for user in api_data
                if "id" in user
                and "address" in user
                and "company" in user
            ])

            customers = customers.merge(api_df,on="customer_id",how="left")

            print("API enrichment successful!")

        except requests.exceptions.Timeout:

            logging.warning("API request timed out.")

        except requests.exceptions.HTTPError as error:

            logging.warning("API HTTP error: %s", error)

        except requests.exceptions.RequestException as error:

            logging.warning("API connection error: %s", error)

        except (ValueError, KeyError, TypeError) as error:

            logging.warning("Invalid API response: %s", error)

        return customers

class DataJoining:

    def join_data(self, customers, sales, tickets):

        print("\nPerforming dataset joins...")

        inner = pd.merge(customers,sales,on="customer_id",how="inner")

        left = pd.merge(customers,sales,on="customer_id",how="left")

        outer = pd.merge(customers,sales,on="customer_id",how="outer")

        customer_tickets = pd.merge(customers,tickets,on="customer_id",how="left")

        inner.to_csv(PROCESSED / "inner_join.csv",index=False)

        left.to_csv(PROCESSED / "left_join.csv",index=False)

        outer.to_csv(PROCESSED / "outer_join.csv",index=False)

        customer_tickets.to_csv(PROCESSED / "customer_tickets.csv",index=False)

        print("Inner join rows:", len(inner))
        print("Left join rows:", len(left))
        print("Outer join rows:", len(outer))

        return inner, left, outer, customer_tickets

class DataAnalysis:

    def analyse(self, customers, sales, tickets):

        print("\nPerforming numerical analysis...")

        total_revenue = sales["revenue"].sum()

        average_revenue = sales["revenue"].mean()

        total_customers = customers["customer_id"].nunique()

        city_summary = (
            customers.groupby("city")
            .agg(
                total_customers=("customer_id", "nunique"),
                average_age=("age", "mean"),
                average_tenure=("tenure_months", "mean")
            )
            .reset_index()
        )

        product_summary = (sales.groupby("product")
            .agg(
                total_revenue=("revenue", "sum"),
                total_sales=("sale_id", "count")
            )
            .reset_index()
        )

        ticket_summary = (tickets.groupby("category").size().reset_index(name="ticket_count"))

        print("Total customers:", total_customers)
        print("Total revenue:", round(total_revenue, 2))
        print("Average revenue:", round(average_revenue, 2))

        city_summary.to_csv(PROCESSED / "city_summary.csv",index=False)

        product_summary.to_csv(PROCESSED / "product_summary.csv",index=False)

        ticket_summary.to_csv(PROCESSED / "ticket_summary.csv",index=False)

        return (
            total_customers,
            total_revenue,
            average_revenue,
            city_summary,
            product_summary,
            ticket_summary
        )

class Visualisation:

    def create_charts(self, sales, customers, tickets):

        print("\nCreating visualisations...")

        revenue_trend = (sales.groupby("sale_date")["revenue"].sum().sort_index())

        plt.figure(figsize=(9, 5))
        revenue_trend.plot(kind="line", marker="o")
        plt.title("Chart 1 - Revenue Trend")
        plt.xlabel("Sale Date")
        plt.ylabel("Revenue")
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(CHARTS / "01_revenue_trend.png")
        plt.close()

        product_revenue = (sales.groupby("product")["revenue"].sum())

        plt.figure(figsize=(8, 5))
        product_revenue.plot(kind="bar")
        plt.title("Chart 2 - Revenue by Product")
        plt.xlabel("Product")
        plt.ylabel("Total Revenue")
        plt.tight_layout()
        plt.savefig(CHARTS / "02_product_revenue.png")
        plt.close()
        plt.figure(figsize=(8, 5))
        plt.hist(customers["age"],bins=8,edgecolor="black")
        plt.title("Chart 3 - Customer Age Distribution")
        plt.xlabel("Age")
        plt.ylabel("Number of Customers")
        plt.tight_layout()
        plt.savefig(CHARTS / "03_customer_age.png")
        plt.close()
        plt.figure(figsize=(8, 5))

        plt.scatter(customers["age"],customers["tenure_months"])
        plt.title("Chart 4 - Customer Age vs Tenure")
        plt.xlabel("Customer Age")
        plt.ylabel("Tenure in Months")
        plt.tight_layout()
        plt.savefig(CHARTS / "04_age_vs_tenure.png")
        plt.close()

        ticket_counts = tickets["category"].value_counts()

        plt.figure(figsize=(8, 5))
        ticket_counts.plot(kind="bar")
        plt.title("Chart 5 - Support Tickets by Category")
        plt.xlabel("Ticket Category")
        plt.ylabel("Number of Tickets")
        plt.tight_layout()
        plt.savefig(CHARTS / "05_ticket_categories.png")
        plt.close()

        print("All five charts saved successfully!")

def generate_report(
    datasets,
    total_customers,
    total_revenue,
    average_revenue,
    city_summary,
    product_summary,
    ticket_summary
):

    print("\nGenerating EDA report...")

    report = []

    report.append("ENTERPRISE AI PLATFORM - DAY 1 EDA REPORT")

    report.append("=" * 50)

    for name, df in datasets.items():

        report.append(f"\nDATASET: {name}")

        report.append(f"Rows: {len(df)}")

        report.append(f"Columns: {len(df.columns)}")

        report.append(f"Missing values: {df.isnull().sum().sum()}")

        report.append("\nColumn information:")

        report.append(str(df.dtypes))

        report.append("\nStatistical summary:")

        report.append(str(df.describe(include="all")))

    report.append("\nBUSINESS SUMMARY")

    report.append(f"Total unique customers: {total_customers}")

    report.append(f"Total revenue: {total_revenue:.2f}")

    report.append(f"Average revenue per sale: {average_revenue:.2f}")

    report.append("\nCITY SUMMARY")

    report.append(city_summary.to_string(index=False))

    report.append("\nPRODUCT SUMMARY")

    report.append(product_summary.to_string(index=False))

    report.append("\nSUPPORT TICKET SUMMARY")

    report.append(ticket_summary.to_string(index=False))

    report.append("\nCHARTS GENERATED: 5")

    report.append("\nDAY 1 DATA ENGINEERING COMPLETED.")

    report_path = REPORTS / "eda_report.txt"

    with open(report_path,"w",encoding="utf-8") as file:

        file.write("\n".join(report))

    print("EDA report saved:", report_path)

def main():

    create_sample_data()

    ingestion = DataIngestion()
    datasets = ingestion.load_all()

    cleaning = DataCleaning()
    datasets = cleaning.clean(datasets)

    api = APIEnrichment()

    datasets["customers"] = api.enrich(datasets["customers"])

    for name, df in datasets.items():

        if name == "employees":
            df.to_excel(PROCESSED / f"{name}_cleaned.xlsx",index=False)
        else:
            df.to_csv(PROCESSED / f"{name}_cleaned.csv",index=False)

    joining = DataJoining()

    joining.join_data(datasets["customers"],datasets["sales"],datasets["tickets"])

    analysis = DataAnalysis()

    results = analysis.analyse(datasets["customers"],datasets["sales"],datasets["tickets"])

    visualisation = Visualisation()

    visualisation.create_charts(datasets["sales"],datasets["customers"],datasets["tickets"])

    generate_report(datasets,*results)

    print("\n===================================")
    print(" DAY 1 COMPLETED SUCCESSFULLY!")
    print("===================================")
    print("Check these folders:")
    print("data/raw/")
    print("data/processed/")
    print("charts/")
    print("reports/")
    print("===================================")

if __name__ == "__main__": main()
