"""
Empirical probe: what can the Anthropic code-execution sandbox actually do?

Settles the open questions from decision 003 / poc-scope.md that the docs don't answer:
  - Python version
  - which data-science packages are pre-installed (statsmodels, pandas, matplotlib, ...)
  - whether `pip install` works at runtime (DoWhy) -> the package-egress question
  - whether the container has outbound network to a public data host (FRED)
      -> decides direct-in-container load vs web_fetch-then-write for public data

Run locally (NOT from inside another agent):
    pip install anthropic
    export ANTHROPIC_API_KEY=sk-ant-...
    python3 harness/egress_probe.py

It asks the model to run one diagnostic script in the sandbox and report raw output.
"""
from __future__ import annotations

import anthropic

MODEL = "claude-opus-4-8"

PROBE = r"""
Run this exact Python in the code execution tool and show me the full raw stdout,
verbatim, with no commentary:

import sys, importlib, subprocess, urllib.request
print("PYTHON:", sys.version)

for pkg in ["pandas","numpy","scipy","statsmodels","sklearn","matplotlib","seaborn"]:
    try:
        m = importlib.import_module(pkg)
        print(f"PREINSTALLED {pkg}: {getattr(m,'__version__','?')}")
    except Exception as e:
        print(f"MISSING {pkg}: {e}")

# runtime pip install (the DoWhy / package-egress question)
try:
    r = subprocess.run([sys.executable,"-m","pip","install","dowhy","--quiet"],
                       capture_output=True, text=True, timeout=180)
    print("PIP_RC:", r.returncode)
    print("PIP_ERR_TAIL:", (r.stderr or "")[-400:])
    try:
        import dowhy; print("DOWHY:", dowhy.__version__)
    except Exception as e:
        print("DOWHY_IMPORT_FAILED:", e)
except Exception as e:
    print("PIP_EXCEPTION:", e)

# outbound network to a public data host (FRED)
try:
    req = urllib.request.Request(
        "https://fred.stlouisfed.org/graph/fredgraph.csv?id=UNRATE",
        headers={"User-Agent":"probe"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        body = resp.read().decode("utf-8")
        print("NETWORK_OK bytes:", len(body), "head:", body[:40].replace(chr(10),' '))
except Exception as e:
    print("NETWORK_BLOCKED:", type(e).__name__, str(e)[:200])
"""


def main() -> None:
    client = anthropic.Anthropic()
    print(f"probing {MODEL} code-execution sandbox…\n")
    resp = client.messages.create(
        model=MODEL,
        max_tokens=4096,
        tools=[{"type": "code_execution_20260521", "name": "code_execution"}],
        messages=[{"role": "user", "content": PROBE}],
    )
    for block in resp.content:
        t = getattr(block, "type", "")
        if t == "text":
            print(block.text)
        elif "code_execution_tool_result" in t:
            content = getattr(block, "content", None)
            stdout = getattr(content, "stdout", None)
            if stdout:
                print("---- sandbox stdout ----")
                print(stdout)
    print("\n(stop_reason:", resp.stop_reason, ")")


if __name__ == "__main__":
    main()
