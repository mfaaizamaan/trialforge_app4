"""Constrained, read-only tools that agents may call. No tool executes arbitrary SQL or code."""
from __future__ import annotations

import duckdb

from .datasets import REQUIRED, table_summary
from .mapping import DOMAIN_ID, EVENT_TABLE, _rows, make_set


def list_tables(con: duckdb.DuckDBPyConnection) -> list[dict]:
    return table_summary(con)


def describe_table(con: duckdb.DuckDBPyConnection, table: str) -> list[dict]:
    if table not in REQUIRED:
        raise ValueError(f"unknown table '{table}'")
    return [{"column": r[0], "type": r[1]} for r in con.execute(f"describe {table}").fetchall()]


def search_concepts(con: duckdb.DuckDBPyConnection, text: str, domain: str, limit: int = 15) -> list[dict]:
    """Case-insensitive substring search over concept names, with patient counts."""
    if domain not in DOMAIN_ID:
        raise ValueError("domain must be condition, drug or visit")
    tbl, ccol, _ = EVENT_TABLE[domain]
    has_code = any(r[0] == "concept_code" for r in con.execute("describe concept").fetchall())
    code_clause = "or lower(coalesce(cast(c.concept_code as varchar), '')) like ?" if has_code else ""
    params = [DOMAIN_ID[domain], f"%{text.strip().lower()}%"] + ([f"%{text.strip().lower()}%"] if has_code else [])
    rows = _rows(con, f"""
        select c.concept_id, c.concept_name, c.vocabulary_id, c.concept_class_id,
               (select count(distinct person_id) from {tbl} e where e.{ccol} in (select a.descendant_concept_id from concept_ancestor a where a.ancestor_concept_id = c.concept_id) or e.{ccol} = c.concept_id) as patients
        from concept c where c.domain_id = ? and (lower(c.concept_name) like ? {code_clause})
        order by patients desc, c.concept_name limit {int(limit)}""", params)
    return [{"concept_id": int(r[0]), "name": r[1], "vocabulary": r[2], "class": r[3], "patients": int(r[4])} for r in rows]


def count_concepts(con: duckdb.DuckDBPyConnection, domain: str, concept_ids: list[int]) -> dict:
    tbl, ccol, dcol = EVENT_TABLE[domain]
    make_set(con, "_tool_set", [int(i) for i in concept_ids])
    n, p = _rows(con, f"select count(*), count(distinct person_id) from {tbl} where {ccol} in (select concept_id from _tool_set)")[0]
    return {"records": int(n), "patients": int(p)}


TOOLS = {"list_tables": list_tables, "describe_table": describe_table,
         "search_concepts": search_concepts, "count_concepts": count_concepts}
