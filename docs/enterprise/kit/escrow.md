# Source-code escrow

Enterprise customers can ask for the source code of the exact version they run, its build tooling and any
customer-specific work to be held by an independent escrow agent. It is released to them if DataSpoof can no
longer support the product.

## How it works
1. **Agreement.** A three-party agreement between DataSpoof, the customer and an escrow agent. Use an
   established agent; the agent's own agreement is used.
2. **Deposit.** At each feature release (at least every 6 months), DataSpoof deposits:
    - the source code of the version the customer runs;
    - build instructions (`deploy/hub/Dockerfile`, `pyproject.toml`, the Rust toolchain version);
    - the dependency list and SBOM;
    - deployment kits;
    - the release's documentation.
3. **Verification.** Optionally, the agent builds the deposit independently to show it compiles to a working
   Hub. This is recommended once a year.
4. **Release conditions.** Typically, DataSpoof:
    - becomes insolvent or ceases business;
    - stops supporting the version during a paid support term and doesn't cure this within [60] days of notice;
    - or is acquired and the acquirer won't honour support.
5. **Use after release.** The customer may use and modify the code only to support its own installation.

## Why escrow when the code is open source
MLPilot is open source (MIT) and public today. Escrow still adds three things:
- a verified copy of the exact build the customer runs, with its toolchain;
- any customer-specific connectors or solutions built under contract;
- protection if a future release adds components that aren't public.

## Cost
Escrow agents charge a yearly fee, usually paid by the customer or shared. Ask support@dataspoof.in.
