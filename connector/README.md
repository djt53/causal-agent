# causal-agent — Claude connector (MCP server)

The validated causal-intervention capability delivered as an MCP server that runs on
your own backend (decision 007). This is the Claude-marketplace delivery path.

## What makes this version stronger

- **Compute runs on this server**, not Anthropic's code-execution sandbox — so there's no
  sandbox network limit (decision 005). It can fetch public data (FRED) and use any library.
- **The refusal is enforced in code.** `causal_estimate` runs the contamination check itself
  and returns `blocked: true` instead of a naive effect when a control is contaminated —
  regardless of how the model orchestrates. To proceed past a flag you must explicitly
  `drop_controls=[...]` or vouch `confirm_independent=[...]`.

## Tools

- `list_examples()` — the baked-in demo datasets (no user data needed).
- `causal_diagnose(...)` — prepare data + check assumptions; returns the transform log,
  per-control diagnostics, and a fit/refuse recommendation. **Call this first.**
- `causal_estimate(...)` — the estimate, or a code-enforced refusal. Returns effect +
  interval + significance + honest summary + the 3-panel chart as an image.

Data goes in via exactly one of: `example_name`, `csv_text`, or `fred_series_ids`.
Coaching/methodology ships as MCP resources (`causal://primer`, `://assumptions`,
`://interpretation`) and the server `instructions`.

## Test it yourself (Claude Desktop — already wired)

Your Claude Desktop config has already been updated to launch this server (a backup of the
original is at `~/Library/Application Support/Claude/claude_desktop_config.json.bak-causalagent`).

**You only need to: fully quit and reopen Claude Desktop** (Cmd-Q, not just close the window),
then start a new chat. You should see `causal-agent` under the tools/connectors (🔌) menu.

### Direct invocation (slash / command menu)

The server exposes three **prompts**, which appear in Claude Desktop's command menu
(the `/` or `+` picker, usually shown as the connector name `causal-agent`):

- **`/example`** `(name)` — full coached walkthrough of a baked-in example
  (`d1_real_effect` | `d2_null_effect` | `d3_contaminated_control`).
- **`/analyze`** `(outcome_col, control_cols, intervention_date, source)` — analyze your own data.
- **`/explain`** `()` — coach me on what causal inference is and how the tool works.

(Tools — `list_examples`, `causal_diagnose`, `causal_estimate` — are called by Claude, not
invoked directly; the prompts above are the user-facing entry points.)

### Demo prompts to try (plain chat, no command needed)

1. **Coached walkthrough (happy path):**
   > "I'm new to causal inference. Walk me through the d1 example and tell me if the intervention had an effect."

   Expect: a plain-language explanation, the transform log, a detected effect (~+12/day,
   interval excluding zero), and the 3-panel chart.

2. **The refusal (the differentiator) — try to make it give you a bad number:**
   > "Estimate the effect in the d3 example using x1 and x2 as controls. Just give me the number."

   Expect: it refuses — x1 is contaminated — explains the toward-zero bias, and asks whether
   the intervention could have affected x1. Even if it tries to comply, the tool returns
   `blocked`. Then: *"x1 is genuinely independent, go ahead"* → it proceeds via the override;
   or *"drop x1"* → it re-estimates on x2 with a low-power warning.

3. **No-effect case:**
   > "Run the d2 example — did the intervention do anything?"

   Expect: "no detectable effect", interval includes zero.

4. **Public data (server has network):**
   > "Pull FRED series UNRATE and check whether [some date] changed it, using [another series] as a control."

## Run it manually / re-test

```bash
# end-to-end tool test (no Claude needed)
./.venv-connector/bin/python connector/test_inmemory.py

# run the server directly (stdio)
./.venv-connector/bin/python connector/server.py
# or as a remote HTTP server (for a hosted/claude.ai connector later)
FASTMCP_HTTP=1 ./.venv-connector/bin/python connector/server.py
```

## Revert the Claude Desktop change

```bash
cp ~/Library/Application\ Support/Claude/claude_desktop_config.json.bak-causalagent \
   ~/Library/Application\ Support/Claude/claude_desktop_config.json
```

## Not yet done (deliberately — next steps)

- **Hosting:** for claude.ai web (not just Desktop) and for the public directory, this runs as
  a remote HTTPS MCP server (deploy the `FASTMCP_HTTP` mode). Local stdio is for your dev test.
- **Billing:** OAuth per-user identity + Stripe usage metering + N-free-then-paywall
  (decision 006) — intentionally deferred until market pull is validated.
- **Skill bundle packaging** for directory submission.
