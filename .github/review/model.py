"""Review results and the durable state of one PR, independent of GitHub I/O."""

from __future__ import annotations

import html
import json
import re
from dataclasses import asdict, dataclass, field

TEXT = {"type": "string"}
KEY = ("cause", "behavior", "scope")
FIELDS = {
    **dict.fromkeys(KEY, TEXT),
    "severity": {"type": "string", "enum": ["blocker", "suggestion"]},
    "path": TEXT,
    "line": {"type": "integer"},
    "evidence": TEXT,
    "also": {"type": "array", "items": TEXT},
    "acceptance": TEXT,
}
PROOF = {"id": TEXT, "proof": TEXT}
SHA = re.compile("[a-f0-9]{40}")
MARKER = "<!-- ordo-ai-review "


@dataclass
class Report:
    description: str
    findings: list[dict]
    verified: list[dict]
    verdict: str
    receipt: str

    @classmethod
    def schema(cls) -> dict:
        arrays = {}
        for name, fields in (("findings", FIELDS), ("verified", PROOF)):
            arrays[name] = {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": list(fields),
                    "properties": fields,
                    "additionalProperties": False,
                },
            }
        props = {
            "description": TEXT,
            "receipt": TEXT,
            **arrays,
            "verdict": {"type": "string", "enum": ["clear", "blocked"]},
        }
        return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}

    @staticmethod
    def check_finding(item: dict) -> None:
        if (
            not isinstance(item, dict)
            or item.keys() != FIELDS.keys()
            or any(
                not isinstance(item[k], str) or not item[k].strip()
                for k in FIELDS
                if k not in ("line", "also")
            )
            or any(not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", item[k]) for k in KEY)
            or item["severity"] not in ("blocker", "suggestion")
            or type(item["line"]) is not int
            or item["line"] < 1
            or not isinstance(item["also"], list)
            or any(not isinstance(x, str) or not x.strip() for x in item["also"])
        ):
            raise ValueError("Invalid review finding")

    def validate(self, receipt: str) -> None:
        if (
            self.receipt != receipt
            or not isinstance(self.description, str)
            or not self.description.strip()
            or not isinstance(self.findings, list)
            or not isinstance(self.verified, list)
        ):
            raise ValueError("Incomplete review")
        for item in self.findings:
            self.check_finding(item)
        for proof in self.verified:
            if (
                not isinstance(proof, dict)
                or proof.keys() != PROOF.keys()
                or any(not isinstance(x, str) or not x.strip() for x in proof.values())
            ):
                raise ValueError("Invalid verification")
        blocked = any(item["severity"] == "blocker" for item in self.findings)
        if self.verdict != ("blocked" if blocked else "clear"):
            raise ValueError("Inconsistent review verdict")


@dataclass
class Review:
    version: int = 1
    cycle: int = 1
    heads: list[str] = field(default_factory=list)
    start: str = ""
    scope: str = "full"
    findings: dict[str, dict] = field(default_factory=dict)
    last_command: int = 0
    both_clear: bool = False

    @property
    def blocked(self) -> bool:
        return any(
            f["status"] in ("open", "regressed") and f["severity"] == "blocker"
            for f in self.findings.values()
        )

    @property
    def verdict(self) -> str:
        if self.blocked:
            return "paused" if len(self.heads) >= 3 else "changes requested"
        return "clean" if self.both_clear else "awaiting review"

    @classmethod
    def load(cls, body: str) -> Review:
        # The bot marker and visible summary must agree with the stored state.
        raw = json.loads(body.partition("\n")[0].removeprefix(MARKER).removesuffix(" -->"))
        review = cls(**raw)
        if (
            raw.keys() != asdict(review).keys()
            or type(review.version) is not int
            or review.version != 1
            or type(review.cycle) is not int
            or review.cycle < 1
            or type(review.last_command) is not int
            or review.last_command < 0
            or type(review.both_clear) is not bool
            or not isinstance(review.findings, dict)
            or review.scope not in ("full", "incremental", "full (history changed)")
            or not isinstance(review.heads, list)
            or not review.heads
            or len(set(review.heads)) != len(review.heads)
            or not all(SHA.fullmatch(s) for s in [review.start, *review.heads])
        ):
            raise ValueError("Invalid review state")
        for i, (fid, entry) in enumerate(review.findings.items(), 1):
            if (
                fid != f"F{i:03}"
                or entry.keys() != FIELDS.keys() | {"status", "proof"}
                or entry["status"] not in ("open", "regressed", "resolved", "dismissed")
                or not isinstance(entry["proof"], str)
                or bool(entry["proof"]) != (entry["status"] in ("resolved", "dismissed"))
            ):
                raise ValueError("Invalid finding history")
            Report.check_finding({k: entry[k] for k in FIELDS})
        if review.render() != body:
            raise ValueError("Review summary has been edited")
        return review

    @staticmethod
    def combine(old: dict, item: dict, same_round: bool) -> dict:
        # Keep the most severe example in a round. On a new revision prefer
        # the current location, retaining other known instances until verified.
        primary, other = item, old
        if same_round and (old["severity"] == "blocker" or item["severity"] == "suggestion"):
            primary, other = old, item
        locations = [*primary["also"], *other["also"]]
        if same_round:
            locations.append(f"{other['path']}:{other['line']}")
        example = f"{primary['path']}:{primary['line']}"
        severity = "blocker" if "blocker" in (old["severity"], item["severity"]) else "suggestion"
        return {
            **primary,
            "severity": severity,
            "also": list(dict.fromkeys(x for x in locations if x != example)),
        }

    def apply(self, reports: list[Report], changed: dict[str, list]) -> None:
        by_key = {tuple(f[k] for k in KEY): fid for fid, f in self.findings.items()}
        previous = set(self.findings)
        seen = set()
        for report in reports:
            for item in report.findings:
                if not any(lo <= item["line"] <= hi for lo, hi in changed.get(item["path"], [])):
                    continue  # No new feedback outside this patch.
                key = tuple(item[k] for k in KEY)
                fid = by_key.setdefault(key, f"F{len(by_key) + 1:03}")
                old = self.findings.get(fid)
                status = "open"
                if old:
                    if old["status"] == "dismissed":
                        continue
                    status = old["status"]
                    if status == "resolved":
                        if item["evidence"] == old["evidence"]:
                            continue
                        status = "regressed"
                    else:
                        item = self.combine(old, item, fid in seen)
                self.findings[fid] = {**item, "status": status, "proof": ""}
                seen.add(fid)
        for report in reports:
            for check in report.verified:
                fid = check["id"]
                if fid not in previous:
                    raise ValueError("Unknown verification ID")
                entry = self.findings[fid]
                if fid not in seen and entry["status"] in ("open", "regressed"):
                    entry.update(status="resolved", proof=check["proof"])
        self.both_clear = len(reports) == 2 and all(r.verdict == "clear" for r in reports)

    def history(self) -> dict[str, dict]:
        return {fid: entry for fid, entry in self.findings.items() if entry["status"] != "dismissed"}

    @staticmethod
    def plain(value: str) -> str:
        # Keep generated text on one line, without mentions or issue-closing references.
        text = html.escape(" ".join(value.split()), quote=False).replace("@", "＠").replace("#", "＃")
        return re.sub(r"([\\`*_[\]~])", r"\\\1", text).replace("://", "&#58;//")

    def render(self) -> str:
        metadata = json.dumps(asdict(self), ensure_ascii=False, separators=(",", ":"))
        metadata = metadata.replace("<", r"\u003c").replace(">", r"\u003e").replace("--", r"\u002d-")
        lines = [
            f"{MARKER}{metadata} -->",
            "## AI review",
            f"Cycle {self.cycle} · Round {len(self.heads)} · **{self.verdict}**",
            f"{self.scope} · `{self.start[:10]}..{self.heads[-1][:10]}`",
        ]
        if self.verdict == "paused":
            lines.append(
                "\n**Please reconsider the approach.** Would a simpler design address "
                "the outstanding blockers below? After revising, comment `/review restart`."
            )
        for fid, item in self.findings.items():
            lines.append(f"\n### {fid} · {item['severity']} · {item['status']} · {item['cause']}")
            lines.append(self.plain(f"{item['path']}:{item['line']} — {item['evidence']}"))
            if item["also"]:
                lines.append("\nAlso affected: " + self.plain(", ".join(item["also"])))
            if item["proof"]:
                lines.append("\n" + self.plain(item["proof"]))
            else:
                lines.append("\nAudit and fix every instance in this PR. " + self.plain(item["acceptance"]))
        return "\n".join(lines)
