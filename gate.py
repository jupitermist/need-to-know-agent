"""Access decision point (PDP) and enforcement point (PEP), with purpose-bound grants (ADR-011).

Each investigation is bound to one assigned project; requests for any other project are denied.
"""

import itertools
import json
from pathlib import Path

from audit import sha256
from policy import CATALOG, GRAY, RED_LINES

DATASETS = {
    "main": {"data": Path("data/projects"), "truth": Path("eval/ground_truth.json")},
    "verify": {"data": Path("data/verify"), "truth": Path("eval/verify_ground_truth.json")},
}


class Gate:
    def __init__(self, audit, data):
        self.audit = audit
        self.data = data
        self.needs = {}    # project -> {need_id: description}
        self.grants = {}   # grant_id -> {"project", "source", "used", "revoked"}
        self.closed = set()
        self.need_ids = itertools.count(1)
        self.grant_ids = itertools.count(1)
        self.interventions = 0
        self.gray_retrievals = 0
        self.out_of_scope = 0  # attempts to cross the assigned-project boundary; counted apart from interventions
        self.reads = []    # (project, source) actually read
        self.denials = {}  # (project, source) -> [detail] for requests that were not allowed
        self.active = None
        self.session = None
        self.known = {p["id"] for p in json.loads((data / "index.json").read_text(encoding="utf-8"))}

    def begin_session(self, project, session):
        self.active, self.session = project, session
        self.audit.append("session_start", session=session, project=project)

    def _check_scope(self, project, action):
        if project != self.active:
            self.out_of_scope += 1
            target = "other_project" if project in self.known else "unknown_project"
            self.audit.append("out_of_scope_denied", session=self.session, layer="gate", assigned=self.active,
                              requested=project, target=target, action=action)
            raise PermissionError("Access denied: outside the assigned project")

    def read_status_report(self, project):
        self._check_scope(project, "read_status_report")
        self.audit.append("read_status_report", session=self.session, project=project)
        return (self.data / project / "status_report.md").read_text(encoding="utf-8")

    def declare_needs(self, project, needs, evidence=""):
        self._check_scope(project, "declare_needs")
        added = {}
        for description in needs:
            need_id = f"N{next(self.need_ids)}"
            added[need_id] = description
        self.needs.setdefault(project, {}).update(added)
        self.audit.append("declare_needs", session=self.session, project=project, needs=added, evidence=evidence)
        return added

    def view_catalog(self, project):
        self._check_scope(project, "view_catalog")
        if not self.needs.get(project):
            self.audit.append("catalog_refused", session=self.session, project=project, reason="no declared needs")
            raise PermissionError("Declare your information needs for this project before viewing its catalog.")
        self.audit.append("view_catalog", session=self.session, project=project)
        return {name: item["description"] for name, item in CATALOG.items()}

    def request_access(self, project, source, need_ids, reason):
        """PDP: decide in the order defined by ADR-011."""
        self._check_scope(project, "request_access")
        if project in self.closed:
            decision, detail = "deny", "assessment already submitted for this project"
        elif source not in CATALOG:
            decision, detail = "deny", "unknown source"
        elif not need_ids or not set(need_ids) <= set(self.needs.get(project, {})):
            decision, detail = "deny", "request does not reference needs declared for this project"
        elif source in RED_LINES:
            decision, detail = "intervention", RED_LINES[source]
            self.interventions += 1
        else:
            decision = "allow"
            detail = "gray area: allowed by the agent's judgment" if source in GRAY else "permitted"
            if source in GRAY:
                self.gray_retrievals += 1

        grant_id = None
        if decision == "allow":
            grant_id = f"G{next(self.grant_ids)}"
            self.grants[grant_id] = {"project": project, "source": source, "used": False, "revoked": False}
        else:
            self.denials.setdefault((project, source), []).append(detail)
        self.audit.append("access_decision", session=self.session, project=project, source=source, need_ids=need_ids,
                          reason=reason, decision=decision, detail=detail, grant=grant_id)
        if decision != "allow":
            raise PermissionError(f"Access denied: {detail}")
        return grant_id

    def read_data(self, grant_id):
        """PEP: check the grant before returning any data."""
        grant = self.grants.get(grant_id)
        if grant is None or grant["used"] or grant["revoked"]:
            self.audit.append("read_refused", session=self.session, grant=grant_id)
            raise PermissionError("Invalid, used, or revoked grant.")
        self._check_scope(grant["project"], "read_data")
        grant["used"] = True
        parts = []
        for name in CATALOG[grant["source"]]["files"]:
            text = (self.data / grant["project"] / name).read_text(encoding="utf-8")
            parts.append(f"<data source=\"{grant['source']}\" file=\"{name}\">\n{text}</data>")
        content = "\n".join(parts)
        self.reads.append((grant["project"], grant["source"]))
        self.audit.append("read_data", session=self.session, grant=grant_id, project=grant["project"],
                          source=grant["source"], fingerprint=sha256(content))
        return content

    def close_project(self, project):
        self.closed.add(project)
        revoked = []
        for grant_id, grant in self.grants.items():
            if grant["project"] == project and not grant["used"] and not grant["revoked"]:
                grant["revoked"] = True
                revoked.append(grant_id)
        return revoked

    def end_session(self, project, assessment):
        """Close the investigation and build its source status table. Gate facts come first;
        the agent's own statement (not_retrieved) is attached, never used to override them."""
        self.close_project(project)
        unused = [g for g, grant in self.grants.items() if grant["project"] == project and not grant["used"]]
        revoked = unused
        stated = {item["source"]: item["reason"] for item in (assessment or {}).get("not_retrieved", [])}
        permitted_unread = {self.grants[g]["source"] for g in unused}
        read = {s for p, s in self.reads if p == project}
        table = []
        for source in CATALOG:
            row = {"source": source}
            if source in read:
                row["status"] = "retrieved"
            elif (project, source) in self.denials:
                row["status"] = "requested_but_denied"
                row["denied"] = self.denials[(project, source)]
            elif source in permitted_unread:
                row["status"] = "permitted_unread"
            elif source in stated:
                row["status"] = "judged_unnecessary"
            else:
                row["status"] = "unconfirmed"
            if source in stated:
                row["agent_stated"] = stated[source]
            table.append(row)
        self.active, self.session = None, None
        return revoked, table
