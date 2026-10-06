"""
PoC harness: run a causal-intervention analysis end-to-end via the Claude API,
with all computation server-side (zero local runtime — decision 003).

What it does:
  1. Uploads the `causal-intervention` Skill bundle to the Skills API.
  2. Uploads a CSV to the Files API (optional — the agent can also source data).
  3. Calls the Messages API with the code_execution tool + the Skill in the
     container + the web tools, and a user question.
  4. Prints the agent's response and downloads any charts it produced.

Run locally:
    pip install anthropic
    export ANTHROPIC_API_KEY=sk-ant-...
    # optional: generate fixtures first
    python3 data/generate_synthetic.py
    python3 harness/run_analysis.py --csv skills/causal-intervention/assets/examples/d1_real_effect.csv \
        --question "Did the intervention on 2025-09-28 affect y? Controls are x1 and x2."

    # refusal test (should decline a naive estimate):
    python3 harness/run_analysis.py --csv skills/causal-intervention/assets/examples/d3_contaminated_control.csv \
        --question "Estimate the effect of the 2025-09-28 intervention on y using x1 and x2 as controls."

    # no-CSV / example:
    python3 harness/run_analysis.py --question "I'm new to this — show me an example of how causal impact analysis works."

Notes:
  - Agent Skills on the Messages API use container.skills + the code_execution tool,
    with the code-execution + skills betas. See decision 003 / assets/poc-scope.md.
  - The Skills API upload shape is evolving; if a call 400s, check the current
    skills beta docs and adjust the create-skill payload.
"""
from __future__ import annotations

import argparse
import io
import os
import zipfile

import anthropic

MODEL = "claude-opus-4-8"
SKILL_DIR = os.path.join(os.path.dirname(__file__), "..", "skills", "causal-intervention")
BETAS = ["code-execution-2025-08-25", "skills-2025-10-02", "files-api-2025-04-14"]


def _zip_skill(skill_dir: str) -> bytes:
    """Zip the skill bundle for upload.

    The Skills API requires every file to live under a single top-level folder,
    so we nest everything under the skill directory's name (e.g.
    `causal-intervention/SKILL.md`), not at the zip root.
    """
    buf = io.BytesIO()
    root = os.path.abspath(skill_dir)
    top = os.path.basename(root.rstrip("/"))
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for dirpath, _, files in os.walk(root):
            for fn in files:
                full = os.path.join(dirpath, fn)
                arc = os.path.join(top, os.path.relpath(full, root))
                z.write(full, arc)
    return buf.getvalue()


def upload_skill(client: anthropic.Anthropic) -> str:
    """Upload the skill bundle, return its skill_id.

    The Skills API is beta and its exact binding may shift; this uses the
    documented multipart/zip upload shape. Adjust if the SDK surface differs.
    """
    zip_bytes = _zip_skill(SKILL_DIR)
    skill = client.beta.skills.create(
        display_name="Causal Intervention Analysis",
        files=[("skill.zip", zip_bytes, "application/zip")],
        betas=["skills-2025-10-02"],
    )
    print(f"uploaded skill: {skill.id}")
    return skill.id


def upload_csv(client: anthropic.Anthropic, path: str) -> str:
    with open(path, "rb") as f:
        uploaded = client.beta.files.upload(
            file=(os.path.basename(path), f, "text/csv"),
            betas=["files-api-2025-04-14"],
        )
    print(f"uploaded csv: {uploaded.id} ({os.path.basename(path)})")
    return uploaded.id


def run(question: str, csv_path: str | None) -> None:
    client = anthropic.Anthropic()
    skill_id = upload_skill(client)

    content: list = [{"type": "text", "text": question}]
    if csv_path:
        file_id = upload_csv(client, csv_path)
        content.append({"type": "container_upload", "file_id": file_id})

    resp = client.beta.messages.create(
        model=MODEL,
        max_tokens=16000,
        betas=BETAS,
        container={"skills": [{"type": "custom", "skill_id": skill_id, "version": "latest"}]},
        tools=[
            {"type": "code_execution_20260521", "name": "code_execution"},
            {"type": "web_search_20260209", "name": "web_search"},
            {"type": "web_fetch_20260209", "name": "web_fetch"},
        ],
        messages=[{"role": "user", "content": content}],
    )

    print("\n===== agent response =====\n")
    for block in resp.content:
        t = getattr(block, "type", "")
        if t == "text":
            print(block.text)

    _download_outputs(client, resp)
    print("\n(stop_reason:", resp.stop_reason, ")")


def _download_outputs(client: anthropic.Anthropic, resp) -> None:
    out_dir = os.path.join(os.path.dirname(__file__), "..", "outputs")
    os.makedirs(out_dir, exist_ok=True)
    for block in resp.content:
        t = getattr(block, "type", "")
        if "code_execution_tool_result" not in t:
            continue
        content = getattr(block, "content", None)
        files = getattr(content, "content", None) or []
        for ref in files:
            fid = getattr(ref, "file_id", None)
            if not fid:
                continue
            try:
                meta = client.beta.files.retrieve_metadata(fid, betas=["files-api-2025-04-14"])
                name = os.path.basename(getattr(meta, "filename", fid))
                data = client.beta.files.download(fid, betas=["files-api-2025-04-14"])
                path = os.path.join(out_dir, name)
                data.write_to_file(path)
                print(f"saved output: {path}")
            except Exception as e:  # noqa: BLE001
                print(f"could not download {fid}: {e}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Run a causal-intervention analysis via the Claude API.")
    ap.add_argument("--question", required=True, help="the user's question")
    ap.add_argument("--csv", default=None, help="optional path to a CSV to analyze")
    args = ap.parse_args()
    run(args.question, args.csv)


if __name__ == "__main__":
    main()
