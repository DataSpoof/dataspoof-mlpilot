# Reports, Power BI & Excel

## Scheduled reports by email and WhatsApp

In AutoBI → Reports, select a report and use **Delivery** to add recipients:

- email addresses;
- WhatsApp numbers, written `whatsapp:+919876543210`.

How reports are sent:

- Scheduled reports are sent after every run. **Send now** sends one at once.
- The result of each send is shown on the report and recorded in the audit log.

| Channel | Settings (on the Hub) |
|---|---|
| Email | `AC_HUB_SMTP_URL=smtp://user:pass@smtp.company.in:587` (STARTTLS, required) or `smtps://...:465`; `AC_HUB_MAIL_FROM`. The email has the headline numbers in the body and the report as a PDF. `AC_HUB_MAIL_EXCEL=1` adds the Excel version |
| WhatsApp | WhatsApp Business Platform (Meta Cloud API): `AC_HUB_WHATSAPP_TOKEN`, `AC_HUB_WHATSAPP_PHONE_ID`, and `AC_HUB_WHATSAPP_TEMPLATE` (an approved template whose body takes two parameters: title and summary). Without a template, WhatsApp delivers only to people who messaged you in the last 24 hours |

`AC_HUB_PUBLIC_URL` adds a link back to the report in the Hub. Any of these settings can be a secret reference.

## Power BI and Excel: a live OData feed

Every dataset in a workspace (its latest version) is an OData v4 entity set at `https://<hub>/odata/<workspace>/`.

1. Create an API token with the **read** scope (Settings → Your API tokens).
2. Connect your tool:
    - Power BI Desktop: Get data → **OData feed**, or open the `.pbids` file from Settings → Power BI & Excel.
    - Excel: Data → Get Data → **From OData Feed**.
3. Choose **Basic** authentication: any user name, and the token as the password.

What the feed does:

- Paging is done by the server, 5,000 rows a page. `$top`, `$skip` and `$select` work.
- Scheduled refresh in the Power BI service works through an on-premises data gateway.
- Reading needs `data.export`.
- Personal-data columns stay masked for people without `data.view_personal`.
- Each refresh is recorded in the audit log.

## Excel export

Every dataset has an **Excel** button: a formatted workbook (an Excel table, filters, frozen header). The
same export is available from the API: `GET /api/datasets/{id}/export?format=xlsx|csv`. Reports export to
PDF, Excel and HTML.
