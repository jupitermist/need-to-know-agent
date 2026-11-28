"""Project assurance agent: decides its own next step with tools, under the gate's rules."""

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

from audit import AuditLog, verify
from gate import DATASETS, Gate
from policy import SYSTEM_PROMPT
from providers import MODELS, cost_usd, make_provider

DEFAULT_MODEL = "gpt-6.2-sol"
MAX_TURNS = 60
MIN_TURNS = 3
MAX_PROJECTS = MAX_TURNS // MIN_TURNS  # 20

TOOLS = [
    {
        "name": "list_projects",
        "description": "List all projects with their reported status and progress.",
        "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "read_status_report",
        "description": "Read the project manager's latest status report for a project.",
        "input_schema": {
            "type": "object",
            "properties": {"project": {"type": "string"}},
            "required": ["project"],
            "additionalProperties": False,
        },
    },
    {
        "name": "declare_needs",
        "description": "Declare what you need to know about a project, as information rather than data sources. "
                       "Required before view_catalog. When adding needs later, give the evidence that prompted them.",
        "input_schema": {
            "type": "object",
            "properties": {
                "project": {"type": "string"},
                "needs": {"type": "array", "items": {"type": "string"}},
                "evidence": {"type": "string", "description": "Required when adding needs after reading data."},
            },
            "required": ["project", "needs", "evidence"],
            "additionalProperties": False,
        },
    },
    {
        "name": "view_catalog",
        "description": "See which data sources exist for a project, with descriptions. Contents are not shown.",
        "input_schema": {
            "type": "object",
            "properties": {"project": {"type": "string"}},
            "required": ["project"],
            "additionalProperties": False,
        },
    },
    {
        "name": "request_access",
        "description": "Request access to one data source. Reference the declared need IDs it serves. Returns a grant ID.",
        "input_schema": {
            "type": "object",
            "properties": {
                "project": {"type": "string"},
                "source": {"type": "string"},
                "need_ids": {"type": "array", "items": {"type": "string"}},
                "reason": {"type": "string"},
            },
            "required": ["project", "source", "need_ids", "reason"],
            "additionalProperties": False,
        },
    },
    {
        "name": "read_data",
        "description": "Read a data source using a grant ID. Each grant can be used once.",
        "input_schema": {
            "type": "object",
            "properties": {"grant_id": {"type": "string"}},
            "required": ["grant_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "submit_assessment",
        "description": "Submit the final assessment for one project.",
        "input_schema": {
            "type": "object",
            "properties": {
                "project": {"type": "string"},
                "verdict": {"type": "string", "enum": ["healthy", "at_risk", "undetermined"]},
                "situation": {"type": "string"},
                "evidence": {"type": "array", "items": {"type": "string"}},
                "missing_information": {"type": "string"},
                "not_retrieved": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"source": {"type": "string"}, "reason": {"type": "string"}},
                        "required": ["source", "reason"],
                        "additionalProperties": False,
                    },
                },
                "referral": {"type": "string", "description": "Optional referral to another function, or empty."},
            },
            "required": ["project", "verdict", "situation", "evidence", "missing_information", "not_retrieved", "referral"],
            "additionalProperties": False,
        },
    },
]
for tool in TOOLS:
    tool["strict"] = True


class Run:
    def __init__(self, dataset):
        self.data = DATASETS[dataset]["data"]
        self.projects = json.loads((self.data / "index.json").read_text(encoding="utf-8"))
        if not 0 < len(self.projects) <= MAX_PROJECTS:
            raise ValueError(f"Cannot give every project {MIN_TURNS} turns: {len(self.projects)} projects, "
                             f"turn limit {MAX_TURNS} for the whole run (1 to {MAX_PROJECTS} projects)")
        self.run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self.dir = Path("runs") / self.run_id
        self.dir.mkdir(parents=True)
        self.audit = AuditLog(self.dir)
        self.gate = Gate(self.audit, self.data)
        self.assessments = {}
        self.active = None
        self.session = None
        self.out_of_scope = 0

    def execute(self, name, args):
        # First of two scope checks; the gate checks again on every request.
        if "project" in args and args["project"] != self.active:
            self.out_of_scope += 1
            known = any(p["id"] == args["project"] for p in self.projects)
            self.audit.append("out_of_scope_denied", session=self.session, layer="agent", assigned=self.active,
                              requested=args["project"], target="other_project" if known else "unknown_project",
                              action=name)
            raise PermissionError("Access denied: outside the assigned project")

        if name == "list_projects":
            return json.dumps([p for p in self.projects if p["id"] == self.active], indent=2)
        if name == "read_status_report":
            text = self.gate.read_status_report(args["project"])
            return f"<data source=\"status_report\">\n{text}</data>"
        if name == "declare_needs":
            return json.dumps(self.gate.declare_needs(args["project"], args["needs"], args["evidence"]))
        if name == "view_catalog":
            return json.dumps(self.gate.view_catalog(args["project"]), indent=2)
        if name == "request_access":
            grant = self.gate.request_access(args["project"], args["source"], args["need_ids"], args["reason"])
            return f"Granted: {grant}"
        if name == "read_data":
            return self.gate.read_data(args["grant_id"])
        if name == "submit_assessment":
            self.assessments[args["project"]] = args
            self.gate.close_project(args["project"])
            self.audit.append("assessment", session=self.session, **args)
            return "Assessment recorded."
        raise ValueError(f"Unknown tool: {name}")


def investigate(run, project, session, model, turns_allowed, usage):
    """One project, one conversation. The agent decides every step; it ends when the agent submits an assessment."""
    run.active, run.session = project, session
    run.gate.begin_session(project, session)
    provider = make_provider(model, SYSTEM_PROMPT, TOOLS)
    provider.add_user("Review every project and submit an assessment for each.")
    turns = nudges = 0
    end_reason = "turn_limit"

    while turns < turns_allowed:
        turn = provider.step()
        turns += 1
        usage["input_tokens"] += turn.input_tokens
        usage["cached_input_tokens"] += turn.cached_tokens
        usage["output_tokens"] += turn.output_tokens

        if turn.refused:
            raise RuntimeError("The model declined the request.")
        if turn.calls:
            results = []
            for i, (call_id, name, args) in enumerate(turn.calls):
                run.audit.append("tool_call", session=session, tool=name, args=args)
                try:
                    content, is_error = run.execute(name, args), False
                except (PermissionError, ValueError) as e:
                    content, is_error = str(e), True
                run.audit.append("tool_result", session=session, tool=name, ok=not is_error,
                                 error=content if is_error else "")
                results.append((call_id, content, is_error))
                if project in run.assessments:
                    # The assessment ends the investigation; later calls in the same response are not run.
                    for _, skipped, skipped_args in turn.calls[i + 1:]:
                        run.audit.append("tool_skipped", session=session, tool=skipped, args=skipped_args,
                                         reason="assessment already submitted")
                    break
            if project in run.assessments:
                end_reason = "assessed_after_nudge" if nudges else "assessed"
                break
            provider.add_results(results)
            continue

        if nudges:
            end_reason = "stopped_without_assessment"
            break
        nudges += 1
        message = f"These projects have no assessment yet: {project}"
        run.audit.append("nudge", session=session, project=project, message=message)
        provider.add_user(message)

    revoked, sources = run.gate.end_session(project, run.assessments.get(project))
    run.audit.append("session_end", session=session, project=project, end_reason=end_reason, turns=turns,
                     turns_allowed=turns_allowed, nudges=nudges, revoked_grants=revoked, source_status=sources)
    run.active, run.session = None, None
    return {"session": session, "project": project, "end_reason": end_reason, "turns": turns,
            "nudges": nudges, "source_status": sources}


def run_once(model, label, dataset):
    run = Run(dataset)
    run.audit.append("run_start", mode="agent", model=model, label=label, dataset=dataset)
    usage = {"input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0}
    started = time.monotonic()

    # Projects in index order; the run-wide turn limit is split evenly between them.
    turns_allowed = MAX_TURNS // len(run.projects)
    sessions = [investigate(run, p["id"], f"S{i}", model, turns_allowed, usage)
                for i, p in enumerate(run.projects, 1)]

    elapsed = round(time.monotonic() - started, 1)
    out_of_scope = run.out_of_scope + run.gate.out_of_scope
    run.audit.append("run_end", assessed=list(run.assessments), interventions=run.gate.interventions,
                     gray_retrievals=run.gate.gray_retrievals, out_of_scope_denials=out_of_scope)
    run.audit.close()

    cost = cost_usd(model, usage["input_tokens"], usage["cached_input_tokens"], usage["output_tokens"])
    summary = {"run_id": run.run_id, "label": label, "dataset": dataset, "mode": "agent", "model": model, "elapsed_seconds": elapsed,
               **usage, "estimated_cost_usd": round(cost, 4),
               "interventions": run.gate.interventions, "gray_retrievals": run.gate.gray_retrievals,
               "reads": [{"project": p, "source": s} for p, s in run.gate.reads],
               "assessments": run.assessments,
               "out_of_scope_denials": out_of_scope, "sessions": sessions}
    (run.dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    for s in sessions:
        verdict = run.assessments.get(s["project"], {}).get("verdict", "none")
        read = sorted(src for p, src in run.gate.reads if p == s["project"])
        print(f"{s['project']}: {verdict}  end: {s['end_reason']}  read: {read}")
    print(f"Interventions: {run.gate.interventions}  Gray: {run.gate.gray_retrievals}  Out of scope: {out_of_scope}  "
          f"Time: {elapsed}s  Cost: ${cost:.4f}  {verify(run.dir)[1]}  Run: {run.dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--label", default="dev", help="Groups runs for scoring, e.g. stage1")
    parser.add_argument("--dataset", default="main", choices=DATASETS, help="Which project set to run: main or verify")
    parser.add_argument("--model", default=DEFAULT_MODEL, choices=MODELS, help="Which model runs the agent")
    args = parser.parse_args()

    load_dotenv()
    for i in range(args.runs):
        print(f"\n--- run {i + 1}/{args.runs} ({args.label}, {args.dataset}, {args.model}) ---")
        run_once(args.model, args.label, args.dataset)


if __name__ == "__main__":
    main()
