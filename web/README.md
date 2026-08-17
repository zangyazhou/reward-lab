# web/ — interactive visualization dashboard

Reserved for a richer, interactive reward-diagnosis frontend.

The closed loop already generates a self-contained `report.html` (see
`orchestrator/internal/pipeline/report.go`) with a success-rate evolution chart
and per-round diagnostics, so this directory is where an interactive dashboard
would live.

Planned views:

- **Reward evolution timeline** — who proposed each reward, why it was replaced, what changed per round.
- **Multi-round return-curve comparison** — overlaid return curves across reward generations.
- **Per-term reward contribution** — parse the reward expression into terms and show each term's contribution over steps.
- **Reward-hacking correlation panel** — flag "reward up but task metric flat" as a suspicious correlation.
- **Trajectory replay** — policy behavior replay with per-step reward heatmap.

*(Technology choice TBD — a lightweight static frontend is preferred.)*
