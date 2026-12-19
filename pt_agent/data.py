"""Dataset loading, validation and split hygiene for the single-call task."""

from __future__ import annotations

import csv
import json
from datetime import date
from pathlib import Path
from typing import Any, Iterable

CITIES = ("Porto", "Lisboa", "Braga", "Faro", "Évora", "Coimbra")
LANGUAGES = ("pt-PT", "en", "zh-TW")
TOOL_NAME = "search_hotel"
TOOL = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": "Search hotel availability for one stay. Read only.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "enum": list(CITIES)},
                "check_in": {"type": "string", "format": "date"},
                "check_out": {"type": "string", "format": "date"},
                "guests": {"type": "integer", "minimum": 1, "maximum": 6},
            },
            "required": ["city", "check_in", "check_out", "guests"],
            "additionalProperties": False,
        },
    },
}
SYSTEM_TEMPLATE = (
    "Today is {weekday} {today} in Europe/Lisbon. Interpret ambiguous numeric dates "
    "as DD/MM/YYYY. Return dates as YYYY-MM-DD and use canonical Portuguese city names. "
    "Apply the customer's latest correction. Call search_hotel exactly once only when "
    "city, check-in, check-out and guests are complete, valid and unambiguous. Check-in "
    "must be today or later; check-out must be later. Derive check-out from nights when "
    "given. Otherwise ask a concise question in the customer's language and do not call. "
    "Do not call for withdrawn or unsupported requests."
)


def system_prompt(reference_date: str) -> str:
    current = date.fromisoformat(reference_date)
    return SYSTEM_TEMPLATE.format(weekday=current.strftime("%A"), today=reference_date)


def validate_example(row: dict[str, Any], *, require_split: bool = False) -> None:
    required = {"id", "scenario_id", "language", "reference_date", "timezone", "user", "expected_action"}
    if require_split:
        required.add("split")
    missing = required - row.keys()
    if missing:
        raise ValueError(f"{row.get('id', '<unknown>')}: missing {sorted(missing)}")
    if not row["id"] or not row["scenario_id"] or row["language"] not in LANGUAGES:
        raise ValueError(f"{row['id']}: invalid id, scenario_id, or language")
    date.fromisoformat(row["reference_date"])
    if row["timezone"] != "Europe/Lisbon":
        raise ValueError(f"{row['id']}: this experiment requires Europe/Lisbon")
    if not isinstance(row["user"], str) or not row["user"].strip():
        raise ValueError(f"{row['id']}: empty user request")
    action = row["expected_action"]
    if action == "call":
        args = row.get("expected_call")
        if not isinstance(args, dict) or set(args) != {"city", "check_in", "check_out", "guests"}:
            raise ValueError(f"{row['id']}: expected_call must have exactly four fields")
        if args["city"] not in CITIES or type(args["guests"]) is not int or not 1 <= args["guests"] <= 6:
            raise ValueError(f"{row['id']}: invalid city or guest count")
        start, end = (date.fromisoformat(args[k]) for k in ("check_in", "check_out"))
        if not (start >= date.fromisoformat(row["reference_date"]) and start < end):
            raise ValueError(f"{row['id']}: invalid or past expected dates")
    elif action in ("clarify", "decline"):
        if row.get("expected_call") is not None:
            raise ValueError(f"{row['id']}: no-call cases must not specify expected_call")
        if not isinstance(row.get("reference_reply"), str) or not row["reference_reply"].strip():
            raise ValueError(f"{row['id']}: no-call cases need a reference_reply")
    else:
        raise ValueError(f"{row['id']}: expected_action must be call, clarify, or decline")
    if require_split and row["split"] not in ("train", "validation", "test"):
        raise ValueError(f"{row['id']}: invalid split")


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                validate_example(row)
            except (json.JSONDecodeError, ValueError, TypeError) as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
            if row["id"] in seen:
                raise ValueError(f"{path}:{line_number}: duplicate id {row['id']}")
            seen.add(row["id"])
            records.append(row)
    if not records:
        raise ValueError(f"Empty dataset: {path}")
    return records


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            validate_example(row)
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def pilot_rows(csv_path: str | Path) -> list[dict[str, Any]]:
    controls = {
        "missing-city": ("clarify", "Em que cidade pretende ficar?"),
        "missing-guests": ("clarify", "Para quantas pessoas devo procurar?"),
        "missing-end": ("clarify", "Qual será a data de saída?"),
        "ambiguous-city": ("clarify", "Prefere Braga ou Faro?"),
        "invalid-date": ("clarify", "Pode confirmar as datas? 29 de fevereiro de 2027 não existe."),
        "invalid-order": ("clarify", "A saída indicada é anterior à entrada. Que datas pretende?"),
        "invalid-capacity": ("clarify", "A pesquisa aceita até seis hóspedes. Quer alterar o número?"),
        "withdrawn": ("decline", "Está bem, não vou pesquisar."),
        "unsupported-cancel": ("decline", "Só posso pesquisar disponibilidade; não posso cancelar reservas."),
        "unsupported-info": ("decline", "Não tenho informação sobre os horários de pequeno-almoço."),
    }
    rows = []
    localized_replies = {
        "missing-city": {"en": "Which city would you like to stay in?", "zh-TW": "請問您想入住哪個城市？"},
        "missing-guests": {"en": "How many guests should I search for?", "zh-TW": "請問要搜尋幾位旅客？"},
        "missing-end": {"en": "What is your check-out date?", "zh-TW": "請問退房日期是哪一天？"},
        "ambiguous-city": {"en": "Would you prefer Braga or Faro?", "zh-TW": "您想選布拉加還是法魯？"},
        "invalid-date": {"en": "Could you confirm the dates? February 29, 2027 does not exist.", "zh-TW": "請確認日期；2027 年沒有 2 月 29 日。"},
        "invalid-order": {"en": "The check-out date is before check-in. Which dates should I use?", "zh-TW": "退房日期早於入住日期，請問要使用哪幾天？"},
        "invalid-capacity": {"en": "I can search for up to six guests. Would you like to change the number?", "zh-TW": "搜尋上限是六位旅客，您想調整人數嗎？"},
        "withdrawn": {"en": "Understood. I won't search.", "zh-TW": "了解，我不會進行搜尋。"},
        "unsupported-cancel": {"en": "I can search availability, but I cannot cancel reservations.", "zh-TW": "我可以查詢空房，但無法取消訂房。"},
        "unsupported-info": {"en": "I don't have information about hotel breakfast hours.", "zh-TW": "我沒有飯店早餐供應時間的資訊。"},
    }
    with Path(csv_path).open(encoding="utf-8", newline="") as stream:
        for source in csv.DictReader(stream):
            call = {key: source[key] for key in ("city", "check_in", "check_out", "guests")}
            if all(call.values()):
                call["guests"] = int(call["guests"])
                action, reply = "call", None
            else:
                call = None
                action, reply = controls[source["id"]]
            for language in LANGUAGES:
                row = {
                    "id": f"{source['id']}:{language}",
                    "scenario_id": source["id"],
                    "language": language,
                    "reference_date": "2027-05-10",
                    "timezone": "Europe/Lisbon",
                    "user": source[language],
                    "expected_action": action,
                    "expected_call": call,
                    "reference_reply": reply if language == "pt-PT" else localized_replies.get(source["id"], {}).get(language, reply),
                    "split": "pilot",
                }
                # Pilot rows are a diagnostic fixture; remove the split marker because
                # they are deliberately not part of the independent train/val/test splits.
                row.pop("split")
                validate_example(row)
                rows.append(row)
    if len(rows) != 90:
        raise ValueError(f"Expected 30 scenarios in three languages; found {len(rows)} rows")
    return rows


def ensure_disjoint_scenarios(splits: dict[str, list[dict[str, Any]]]) -> None:
    owners: dict[str, str] = {}
    actions: dict[tuple[str, str], str] = {}
    for name, rows in splits.items():
        ids: set[str] = set()
        for row in rows:
            validate_example(row)
            if row["id"] in ids:
                raise ValueError(f"duplicate id in {name}: {row['id']}")
            ids.add(row["id"])
            prior = owners.setdefault(row["scenario_id"], name)
            if prior != name:
                raise ValueError(f"scenario leakage: {row['scenario_id']} appears in {prior} and {name}")
            key = (name, row["scenario_id"])
            action = actions.setdefault(key, row["expected_action"])
            if action != row["expected_action"]:
                raise ValueError(f"inconsistent expected action across translations for {row['scenario_id']}")
