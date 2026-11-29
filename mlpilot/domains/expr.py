"""A small, safe expression language for KPI formulas and business rules in domain packs.

Formulas are parsed with :mod:`ast` and translated to Polars expressions; only the operators and
functions below are accepted, so a domain pack (possibly written by a customer) can never run code.

* names: concepts of the domain (``revenue``, ``order_id``), mapped to the user's columns
* numbers, strings, ``True`` / ``False`` / ``None``
* arithmetic ``+ - * / // % **``, comparisons, ``and`` / ``or`` / ``not`` (or ``& | ~``)
* aggregations: ``sum mean median min max std count n_unique first last share`` (``share`` = mean
  of a condition), ``quantile(x, q)``
* row functions: ``abs log exp sqrt round clip(x, lo, hi) is_null(x) not_null(x) coalesce(a, b)
  year(d) month(d) day(d) weekday(d) days_between(a, b) today() if_else(cond, a, b)``
* ``per(entity, aggregation)``: aggregate per entity first, then aggregate the results, e.g.
  ``share(per(customer_id, n_unique(order_id)) > 1)`` (repeat-customer rate)
"""

from __future__ import annotations

import ast
import datetime as dt

import polars as pl


class FormulaError(ValueError):
    pass


_AGG = {"sum": lambda e: e.sum(), "mean": lambda e: e.mean(), "median": lambda e: e.median(),
        "min": lambda e: e.min(), "max": lambda e: e.max(), "std": lambda e: e.std(), "count": lambda e: e.count(),
        "n_unique": lambda e: e.drop_nulls().n_unique(), "first": lambda e: e.first(), "last": lambda e: e.last(),
        "share": lambda e: e.cast(pl.Float64).mean()}
_BIN = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b,
        ast.Div: lambda a, b: a / b, ast.FloorDiv: lambda a, b: a // b, ast.Mod: lambda a, b: a % b,
        ast.Pow: lambda a, b: a ** b, ast.BitAnd: lambda a, b: a & b, ast.BitOr: lambda a, b: a | b}
_CMP = {ast.Gt: lambda a, b: a > b, ast.GtE: lambda a, b: a >= b, ast.Lt: lambda a, b: a < b,
        ast.LtE: lambda a, b: a <= b, ast.Eq: lambda a, b: a == b, ast.NotEq: lambda a, b: a != b}


def names_in(formula: str) -> set:
    """Concept names a formula refers to (function names excluded)."""
    try:
        tree = ast.parse(formula, mode="eval")
    except SyntaxError as exc:
        raise FormulaError(f"Invalid formula {formula!r}: {exc.msg}") from exc
    funcs = {n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    return {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id not in funcs
            and n.id not in ("True", "False", "None")}


class _Compiler:
    def __init__(self, mapping: dict):
        self.mapping = mapping
        self.per: list = []                       # [(entity column, inner aggregation expr)]

    def col(self, name: str) -> pl.Expr:
        if name not in self.mapping:
            raise FormulaError(f"concept {name!r} is not mapped to a column")
        return pl.col(self.mapping[name])

    def visit(self, node):
        if isinstance(node, ast.Expression):
            return self.visit(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float, str, bool)) or node.value is None:
                return pl.lit(node.value)
            raise FormulaError(f"unsupported constant {node.value!r}")
        if isinstance(node, ast.Name):
            if node.id in ("True", "False", "None"):
                return pl.lit({"True": True, "False": False, "None": None}[node.id])
            return self.col(node.id)
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
            return _BIN[type(node.op)](self.visit(node.left), self.visit(node.right))
        if isinstance(node, ast.UnaryOp):
            v = self.visit(node.operand)
            if isinstance(node.op, ast.USub):
                return -v
            if isinstance(node.op, ast.UAdd):
                return v
            if isinstance(node.op, (ast.Not, ast.Invert)):
                return ~v
        if isinstance(node, ast.BoolOp):
            vals = [self.visit(v) for v in node.values]
            out = vals[0]
            for v in vals[1:]:
                out = (out & v) if isinstance(node.op, ast.And) else (out | v)
            return out
        if isinstance(node, ast.Compare):
            left, out = self.visit(node.left), None
            for op, right in zip(node.ops, node.comparators):
                if type(op) not in _CMP:
                    raise FormulaError(f"unsupported comparison {type(op).__name__}")
                r = self.visit(right)
                part = _CMP[type(op)](left, r)
                out = part if out is None else (out & part)
                left = r
            return out
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            return self.call(node.func.id, node.args)
        raise FormulaError(f"unsupported syntax: {ast.dump(node)[:80]}")

    def call(self, fn: str, args):
        a = lambda i: self.visit(args[i])         # noqa: E731
        n = len(args)
        if fn in _AGG and n == 1:
            return _AGG[fn](a(0))
        if fn == "quantile" and n == 2 and isinstance(args[1], ast.Constant):
            return a(0).quantile(float(args[1].value))  # type: ignore[arg-type]
        if fn == "per" and n == 2:
            if not isinstance(args[0], ast.Name):
                raise FormulaError("per() needs an entity concept as its first argument")
            if self.per:
                raise FormulaError("only one per() per formula")
            self.per.append((self.mapping.get(args[0].id) or self.col(args[0].id), a(1)))
            return pl.col("__per__")
        one = {"abs": lambda e: e.abs(), "log": lambda e: e.log(), "exp": lambda e: e.exp(), "sqrt": lambda e: e.sqrt(),
               "is_null": lambda e: e.is_null(), "not_null": lambda e: e.is_not_null(),
               "year": lambda e: e.dt.year(), "month": lambda e: e.dt.month(), "day": lambda e: e.dt.day(),
               "weekday": lambda e: e.dt.weekday()}
        if fn in one and n == 1:
            return one[fn](a(0))
        if fn == "round" and n in (1, 2):
            return a(0).round(int(args[1].value) if n == 2 and isinstance(args[1], ast.Constant) else 0)  # type: ignore[arg-type]
        if fn == "clip" and n == 3:
            return a(0).clip(a(1), a(2))
        if fn == "coalesce" and n >= 2:
            return pl.coalesce([self.visit(x) for x in args])
        if fn == "if_else" and n == 3:
            return pl.when(a(0)).then(a(1)).otherwise(a(2))
        if fn == "today" and n == 0:
            return pl.lit(dt.date.today())
        if fn == "days_between" and n == 2:
            return (a(1).cast(pl.Datetime) - a(0).cast(pl.Datetime)).dt.total_seconds() / 86400.0
        raise FormulaError(f"unknown function {fn}() with {n} argument(s)")


def compile_formula(formula: str, mapping: dict) -> tuple:
    """``(expr, per)`` where ``per`` is ``None`` or ``(entity_column, inner_expr)``."""
    try:
        tree = ast.parse(formula, mode="eval")
    except SyntaxError as exc:
        raise FormulaError(f"Invalid formula {formula!r}: {exc.msg}") from exc
    c = _Compiler(mapping)
    expr = c.visit(tree)
    return expr, (c.per[0] if c.per else None)


def evaluate(formula: str, df: pl.DataFrame, mapping: dict):
    """A scalar (aggregated formula) from ``df``."""
    expr, per = compile_formula(formula, mapping)
    frame = df
    if per is not None:
        entity, inner = per
        frame = df.group_by(entity).agg(inner.alias("__per__"))
    out = frame.select(expr.alias("value"))
    if out.height != 1:
        raise FormulaError(f"formula {formula!r} is not an aggregate (it returned {out.height} rows)")
    v = out["value"][0]
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v


def row_mask(formula: str, df: pl.DataFrame, mapping: dict) -> pl.Series:
    """A boolean per row (a business rule): ``True`` where the rule holds; nulls count as holding."""
    expr, per = compile_formula(formula, mapping)
    if per is not None:
        raise FormulaError("per() can't be used in a row rule")
    return df.select(expr.fill_null(True).alias("ok"))["ok"]


def row_values(formula: str, df: pl.DataFrame, mapping: dict, name: str) -> pl.Series:
    expr, per = compile_formula(formula, mapping)
    if per is not None:
        raise FormulaError("per() can't be used in a row feature")
    return df.select(expr.alias(name))[name]
