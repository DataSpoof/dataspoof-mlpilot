"""Domain intelligence: industry knowledge MLPilot applies to your data.

>>> from mlpilot import domains
>>> domains.list_domains()                      # 25 industries
>>> rep = domains.analyze(sales_df)             # detect the domain, map columns, KPIs, rules, use cases
>>> print(rep.summary())
>>> rep.mapping.needs_confirmation              # low-confidence column matches to confirm
>>> feats = domains.add_domain_features(sales_df, "retail")   # RFM, rolling demand, margins, ...
>>> domains.define("RevPAR")                    # terminology with full forms, formulas, related KPIs
>>> domains.glossary("banking", section="risk_compliance")

Each domain is a versioned YAML pack (``mlpilot/domains/packs``); a company pack can extend an
industry pack (``extends: retail``) and override KPI definitions or rules, and extra pack folders
are picked up from ``MLPILOT_DOMAIN_PATH``. KPI formulas and rules use a safe expression language
(:mod:`mlpilot.domains.expr`): packs never run code.
"""

from .core import (SECTIONS, ColumnMapping, DomainMatch, DomainPack, DomainReport, add_domain_features, analyze,
                   check_rules, compute_kpis, define, detect_domain, glossary, list_domains, load_domain, map_columns,
                   recommend_use_cases, register_domain, search_terms, validate_pack)
from .expr import FormulaError

__all__ = ["DomainPack", "DomainReport", "DomainMatch", "ColumnMapping", "SECTIONS", "FormulaError", "list_domains",
           "load_domain", "register_domain", "validate_pack", "detect_domain", "map_columns", "compute_kpis",
           "check_rules", "add_domain_features", "recommend_use_cases", "analyze", "glossary", "define", "search_terms"]
