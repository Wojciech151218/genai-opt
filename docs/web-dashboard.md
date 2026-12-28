# Web Dashboard

The Web Dashboard is an interactive React application used to monitor and control active evolutionary optimization runs in real time as well as inspect historical experiments stored in SQLite checkpoint databases.

## Architecture & Technology

The dashboard resides in the `dashboard/` directory and connects to two lightweight local Python services:

- **React + Vite**: Component-driven UI with fast development HMR and `/api` proxy support.
- **Native WebSockets (`ws://localhost:8765`)**: Two-way telemetry and control channel (`pause` / `resume`) powered by `WebSocketExperimentController`.
- **SQLite History HTTP API (`http://localhost:8766/api`)**: Zero-dependency read-only JSON server (`DashboardAPIServer`) exposing `.checkpoints/*.db` history.
- **Lucide React**: Scalable vector icons.

## Interface Styles & Themes

The header includes an instant style switcher (`data-style`) and a Dark/Light theme toggle (`data-theme`), giving users **4 visual combinations** persisted automatically in `localStorage`:

1. **Liquid Glass (`glass`)**: Immersive glassmorphism layout featuring translucent frosted panels (`backdrop-filter: blur()`), dynamic ambient background orbs reflecting engine state, and smooth card transitions similar to macOS and iOS systems theme.
2. **Modern Developer (`modern`)**: Clean, full-bleed analytical workspace inspired by Google Colab, Google Drive, and TensorBoard — flat surfaces, hairline borders, zero GPU blur or decorative animations, Google Blue / TensorFlow Amber accents, and `JetBrains Mono` code cells for `Phenotype (JSON)` and `Invocation Output`.

## Views & Capabilities

### 1. Live Monitor

- **Engine Controls**: Pause (`pausing` -> `paused`) and resume active optimization runs safely between phases/operations.
- **Live Telemetry**: Displays active iteration, population size, and human-readable phase names.
- **Structured Population Cards**: Renders each genome's `Fitness` badge, formatted `Phenotype (JSON)`, and `Invocation Output` live.
- **Operations Feed**: Streams individual genome/LLM operations and execution durations.

### 2. Database Explorer

- **Database & Experiment Discovery**: Automatically lists `.db` files in `.checkpoints/` (or accepts a custom SQLite file path) and summarizes stored experiments (`Peak Fitness`, `Total Tokens`, checkpoint count).
- **Checkpoints Timeline**: Chronological phase-by-phase history with fitness highlights and timestamps.
- **Saved Population & Offspring Inspection (`Inspector` mode)**: Displays step-level metrics (`Best / Mean / Worst Fitness`, `Step Tokens`, `Duration`) and lets you switch between `Parents` and `Offspring` snapshots.
- **Phase Operations (`Inspector` mode)**: Lists recorded LLM operations with model names and `tokens_in` / `tokens_out` breakdowns.
- **Interactive SVG Charts (`Analytics` mode)**: Switch from `Inspector` to `Analytics` in the explorer toolbar to inspect experiment-wide trends across five dependency-free SVG charts synchronized with `Checkpoints Timeline`:
  - **Fitness Convergence**: Smooth `Best` and `Mean` fitness curves across steps with series toggles and leader gap (`Best - Mean`).
  - **Token Usage**: Dual-axis per-step token bars paired with a cumulative token budget curve and budget share.
  - **Phase Duration**: Stacked bar breakdown of phase execution times per iteration, highlighting the slowest phase.
  - **Population Distribution**: Per-genome fitness bars for the selected checkpoint with `Parents` / `Offspring` toggles and step `Mean` reference line.
  - **Efficiency Curve**: `Peak So Far` and `Step Best` fitness plotted against cumulative tokens spent (`Peak Fitness / 1k Tok`).
- **One-Click ZIP Export (`Export ZIP`)**: Downloads `<experiment_id>.zip` directly in the browser containing standalone theme-resolved `.svg` files (`svg/`) and raw `.csv` datasets (`csv/`) for all five analytics charts.

## Running the Dashboard

### Automatically with an Experiment

Call `.start_dashboard()` on `ExperimentBuilder` so `Engine.run()` starts and stops both the Vite UI and the SQLite History API automatically:

```python
builder = build_haiku_experiment(llm)
builder.start_dashboard()
engine = builder.build().from_checkpoint()
await engine.run()
```

### Standalone Mode (Browsing Saved Databases Without Running an Engine)

Launch the dashboard and SQLite History API server directly without invoking any LLM calls:

```bash
PYTHONPATH=src python3 -m genai_opt.optimizer_engine.dashboard
```

Then open `http://localhost:5173` in your browser.

## Mock engine (no real experiment)

To exercise the UI without running an LLM-backed experiment, start the mock WebSocket server in a second terminal:

```bash
python dashboard/mock_engine.py
```

It listens on `ws://localhost:8765` and streams fake iteration / operation / population telemetry, including pause and resume.
