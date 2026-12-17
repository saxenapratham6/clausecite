"""The clause categories ClauseCite scores.

Names match the CUAD v1 category labels exactly, so gold labels can be read
straight from the dataset. The one-line definitions are ours; they are given
to every model in the same words.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Category:
    name: str
    definition: str
    keywords: tuple[str, ...]  # regexes for the keyword baseline


CATEGORIES: tuple[Category, ...] = (
    Category(
        "Governing Law",
        "Which state's or country's law governs how the contract is interpreted.",
        (r"governed by(?: and construed in accordance with)? the laws? of", r"governing law"),
    ),
    Category(
        "Expiration Date",
        "When the initial term ends, as a date or as a period after signing or another event.",
        (r"initial term", r"shall (?:remain|continue) in (?:full )?(?:force and )?effect (?:until|for)", r"term of this agreement"),
    ),
    Category(
        "Renewal Term",
        "Whether and for how long the contract renews after the initial term, including automatic renewal.",
        (r"automatically renew", r"renewal term", r"successive (?:one|two|\d+)[- ]year"),
    ),
    Category(
        "Notice Period To Terminate Renewal",
        "How much notice a party must give to stop the contract from renewing.",
        (r"(?:days|months)'? (?:prior )?(?:written )?notice of (?:its )?(?:intent|intention|election) (?:not )?to (?:renew|terminate)", r"notice of non-?renewal"),
    ),
    Category(
        "Termination For Convenience",
        "Whether a party may end the contract without cause, for any reason or no reason.",
        (r"for convenience", r"without cause", r"for any reason or no reason", r"at any time (?:upon|on|by giving) .{0,40}notice"),
    ),
    Category(
        "Change Of Control",
        "Rights or obligations triggered by a merger, acquisition, or change in ownership of a party.",
        (r"change (?:of|in) control", r"merger|acquisition of (?:all or )?substantially all"),
    ),
    Category(
        "Anti-Assignment",
        "Limits on assigning or transferring the contract, such as needing the other party's consent.",
        (r"(?:shall|may) not (?:assign|transfer)", r"assign(?:ment)? .{0,60}without the (?:prior )?(?:written )?consent"),
    ),
    Category(
        "Exclusivity",
        "Exclusive dealing: one party may deal only with the other, or rights granted are exclusive.",
        (r"\bexclusive (?:right|license|distributor|basis|supplier|provider)", r"exclusively"),
    ),
    Category(
        "Non-Compete",
        "Restrictions on a party competing with the other, in a field, territory or period.",
        (r"shall not .{0,80}compet", r"non-?compet", r"competing product"),
    ),
    Category(
        "Cap On Liability",
        "A limit on the amount of damages a party can be liable for.",
        (r"liability .{0,120}(?:shall not|will not|in no event) exceed", r"in no event shall .{0,80}aggregate liability", r"limitation of liability"),
    ),
    Category(
        "Audit Rights",
        "A party's right to audit or inspect the other party's books, records or facilities.",
        (r"\baudit", r"inspect .{0,40}(?:books|records)"),
    ),
    Category(
        "Insurance",
        "Requirements to carry insurance, such as coverage types and minimum amounts.",
        (r"maintain .{0,60}insurance", r"insurance coverage", r"general liability insurance"),
    ),
)

NAMES: tuple[str, ...] = tuple(c.name for c in CATEGORIES)
BY_NAME: dict[str, Category] = {c.name: c for c in CATEGORIES}
