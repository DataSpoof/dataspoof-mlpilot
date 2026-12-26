# Identity & access

## Single sign-on

Set `AC_OIDC_ISSUER` and `AC_OIDC_AUDIENCE` for Azure AD / Entra ID, Okta, Google Workspace, Keycloak or any
OIDC provider. See [Hub security](../guide/hub-security.md).

## Directory sync (SCIM 2.0)

When people join, move or leave in your directory, the Hub follows automatically. Someone removed or
disabled is **deactivated at once**: their sessions end and their tokens stop working.

1. In the Console, go to Settings → **Directory sync & groups** → Create directory-sync token. It lasts
   one year and can call the SCIM API only.
2. In your identity provider's enterprise application:
    - set the tenant URL to `https://<your hub>/scim/v2`;
    - set the token to the one from step 1.
3. Assign users and groups to the application.

Supported:

- Users and Groups: create, read, update, patch, delete, and `filter=userName eq "..."`.
- Azure AD's and Okta's PATCH formats.
- A user invited by email in the Hub is linked to the directory's user with the same email.

## Directory groups → workspace roles

Map a directory group to a workspace and a role. Use `*` for every workspace; `*` with `admin` makes a
platform admin. Group mappings apply in two ways:

- to members pushed by SCIM;
- to the groups in an SSO token, when someone signs in.

Memberships that come from the directory are kept apart from ones added by hand. Removing someone from the
group removes only the directory membership.

## Custom roles

A custom role starts from a built-in role (viewer, data_scientist, approver, admin). It **adds or removes
named permissions**:

| Permission | Allows |
|---|---|
| `data.upload` | upload data, pull from connectors, install solutions |
| `data.export` | download raw rows, the Power BI / Excel feed |
| `data.delete` | delete datasets |
| `data.view_personal` | see personal-data columns unmasked |
| `models.train` | run AutoPilot / training |
| `models.deploy` | deploy to non-production |
| `models.deploy_production` | deploy to production |
| `models.approve` | approve promotions (four-eyes still applies) |
| `notebooks.run` | start notebook kernels |
| `members.manage` | change workspace membership |
| `reports.manage` | create, schedule and send reports |

Example: an **analyst** role based on data_scientist, without `data.export` and `data.view_personal`,
can build models and dashboards but can't download raw data or see personal data.

A custom role has the rank of its base role. Adding permissions never raises the rank. Report summaries
stay downloadable for every role, unless a custom role removes `data.export`.
