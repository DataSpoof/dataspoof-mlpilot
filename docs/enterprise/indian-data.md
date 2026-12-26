# Indian data sources

## Spreadsheets as Indian businesses send them

Excel uploads in the Hub are read with `read_indian_excel`. You can also call it yourself:
`from mlpilot.ingestion import read_indian_excel`. It handles:

- **title rows** above the table, such as the company name and "Sales Register 1-Apr-2024 to 31-Mar-2025";
- **merged headers**: "Q1" over "Sales" and "Units" becomes "Q1 Sales" and "Q1 Units";
- **total rows** ("Total", "Grand Total", "Sub Total", "कुल") and blank rows;
- **amounts**:
    - Indian grouping (`12,34,567.50`);
    - `₹`, `Rs.`, `INR`, and a trailing `/-`;
    - negatives in brackets;
    - lakh and crore (`2.5 L`, `50 lakh`, `1.2 Cr`, `3 crore`);
- **Tally's Dr/Cr**: `1,200.00 Dr` becomes +1200 and `300.00 Cr` becomes −300 in a column that has both;
- **day-first dates**: `05-04-2024`, `05/04/2024`, `05.04.2024`, `5-Apr-2024`.

`read_indian_excel(path, return_report=True)` also says what it did: the header row, rows dropped, and
columns converted. For CSVs and API data, `tidy_indian(df)` applies the same rules to amounts, dates and totals.

## Connectors

Add them in Data Lake → Add Source → Add a connector. Then use **Pull data** on the connector to load a new
dataset version. Credentials are always secret references (`env://`, `vault://`, `aws-sm://`, `file://`),
never plain text.

| Source | Settings | Pulls |
|---|---|---|
| **Tally Prime / ERP 9** | `{"url": "http://tally-pc:9000", "company": "ABC Traders"}`. In Tally: F1 Help → Settings → Connectivity → TallyPrime acts as Server, port 9000 | `vouchers` (Day Book, between two dates), `ledgers` (group, opening and closing balance, GSTIN, state) |
| **Zoho Books** | `organization_id`, `dc` (`in` for India), `client_id`, `client_secret`, `refresh_token` (a self-client in the Zoho API console, with read scopes for the modules you pull, e.g. `ZohoBooks.invoices.READ`) | invoices, bills, contacts, items, sales and purchase orders, expenses, payments, journals |
| **SAP Business One** | Service Layer `url` (`https://server:50000/b1s/v1`), `company_db`, `username`, `password`; `ca_bundle` for a private CA | any entity (`Invoices`, `Orders`, `BusinessPartners`, `Items` ...), with an OData `$filter` |
| **Busy Accounting** | `export_path` (an Excel or CSV report exported from Busy) or, for Busy on SQL Server, `url` (`mssql+pyodbc://...`) and a SELECT | the report, or the query result |
| **Google Sheets** | `sheet` (its URL). For a private sheet, `service_account` (the JSON key, as a secret reference), and share the sheet with the service account's email | the sheet (`gid`) or a `worksheet` range |

In Python:

```python
from mlpilot.ingestion import TallySource, ZohoBooksSource
daybook = TallySource("http://tally-pc:9000", company="ABC Traders").vouchers("2024-04-01", "2025-03-31")
```
