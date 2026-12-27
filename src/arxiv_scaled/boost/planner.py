"""The plan lives in the program. The model never sees more than one step."""

import re
from dataclasses import dataclass
from typing import Literal

Kind = Literal["fact", "yes_no", "count", "list", "compare", "multi_hop"]


@dataclass(frozen=True)
class Step:
    # "{1}" stands for the answer of step 1.
    question: str
    kind: Kind
    label: str = ""


@dataclass(frozen=True)
class Plan:
    kind: Kind
    steps: tuple[Step, ...]


_COMPARE = (
    re.compile(
        r"^compare\s+(?P<a>.+?)\s+(?:and|with|to)\s+(?P<b>.+?)(?P<on>\s+(?:on|for|in)\s+.+)?$", re.I
    ),
    re.compile(
        r"differences?\s+between\s+(?P<a>.+?)\s+and\s+(?P<b>.+?)(?P<on>\s+(?:on|for|in)\s+.+)?$",
        re.I,
    ),
    re.compile(r"^(?P<a>.+?)\s+(?:vs\.?|versus)\s+(?P<b>.+?)(?P<on>\s+(?:on|for|in)\s+.+)?$", re.I),
)
# "What <head> does the <noun> that <clause> <verb>?"
_HOP_VERB = re.compile(
    r"^(?P<wh>what|which)\s+(?P<head>.+?)\s+(?P<aux>does|do|did)\s+the\s+(?P<noun>[\w\- ]+?)\s+"
    r"(?:that|which|who)\s+(?P<clause>.+?)\s+(?P<verb>use|report|achieve|require|propose|need|"
    r"train on|evaluate on|run on)$",
    re.I,
)
# "What is the <head> of the <noun> that <clause>?"
_HOP_OF = re.compile(
    r"^(?P<head>.+\b(?:of|used by|used in|reported by|proposed by|introduced by))\s+the\s+"
    r"(?P<noun>[\w\- ]+?)\s+(?:that|which|who)\s+(?P<clause>.+)$",
    re.I,
)
_YES_NO = re.compile(r"^(is|are|was|were|does|do|did|can|could|has|have|will|would|should)\b", re.I)
_LIST = re.compile(r"^(list|name)\b|^(which|what)\s+(are|[\w-]+s\s+(are|do|have))\b", re.I)


def kind_of(question: str) -> Kind:
    if re.match(r"how many\b", question, re.I):
        return "count"
    if _YES_NO.match(question):
        return "yes_no"
    return "list" if _LIST.match(question) else "fact"


_REFERS_BACK = re.compile(r"\b(it|its|they|them|their|those|these|former|latter)\b", re.I)


def refers_back(question: str) -> bool:
    return bool(_REFERS_BACK.search(question))


def single(question: str) -> Plan:
    kind = kind_of(question)
    return Plan(kind, (Step(question, kind),))


def plan(question: str) -> Plan:
    text = " ".join(question.split()).rstrip("?. ")
    for pattern in _COMPARE:
        if match := pattern.search(text):
            topic = match["on"] or ""
            steps = tuple(
                Step(f"What is reported about {name}{topic}?", "fact", name)
                for name in (match["a"], match["b"])
            )
            return Plan("compare", steps)
    if match := _HOP_VERB.match(text):
        first = f"Which {match['noun']} {match['clause']}?"
        last = f"{match['wh']} {match['head']} {match['aux']} {{1}} {match['verb']}?"
    elif match := _HOP_OF.match(text):
        first = f"Which {match['noun']} {match['clause']}?"
        last = f"{match['head']} {{1}}?"
    else:
        return single(question)
    return Plan("multi_hop", (Step(first, "fact"), Step(last, kind_of(last))))
