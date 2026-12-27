import React, { useCallback, useEffect, useMemo, useState } from "react";

interface MemoryTelemetry {
  total_gib: number;
  used_gib: number;
  available_gib: number;
  ceiling_gib: number;
  min_headroom_gib: number;
  used_pct: number;
  within_ceiling: boolean;
}

interface GpuTelemetry {
  available: boolean;
  name?: string;
  util_pct?: number | null;
  temp_c?: number | null;
  power_w?: number | null;
}

interface Telemetry {
  memory: MemoryTelemetry;
  gpu: GpuTelemetry;
  nvpmodel: { available: boolean; mode: string };
  router: {
    online: boolean;
    url?: string;
    status?: {
      active_specialist?: string | null;
      backends?: Record<string, { model_id?: string; healthy?: boolean; loaded?: boolean }>;
      [key: string]: unknown;
    };
  };
  openhands?: {
    online: boolean;
    url?: string;
    http_status?: number;
    error?: string;
  };
}

interface Mission {
  id: string;
  title: string;
  objective: string;
  domain: string;
  status: string;
  current_iteration: number;
  max_iterations: number;
  final_report_md?: string | null;
  created_at: string;
  updated_at: string;
}

interface IterationEntry {
  id: string;
  mission_id: string;
  iteration: number;
  node_name: string;
  summary: string;
  state_json: Record<string, unknown>;
  created_at: string;
}

interface ExperimentRecord {
  id: string;
  mission_id: string;
  iteration: number;
  title: string;
  success: boolean;
  exit_code: number;
  execution_mode: string;
  duration_sec: number;
  code_sha256: string;
  git_commit?: string | null;
  artifact_dir: string;
  metrics_json: Record<string, unknown>;
  stdout_tail: string;
  stderr_tail: string;
  plot_paths_json: string[];
  plot_urls?: string[];
  created_at: string;
}

interface ClaimRecord {
  id: string;
  mission_id: string;
  iteration: number;
  statement: string;
  status:
    | "established_fact"
    | "published_finding"
    | "mathematical_deduction"
    | "computational_result"
    | "hypothesis"
    | "speculation";
  confidence: number;
  provenance_json: string[];
  verified: boolean;
  critique_notes?: string | null;
  created_at: string;
}

interface ApprovalRecord {
  id: string;
  mission_id: string;
  iteration: number;
  action_type: string;
  description: string;
  payload_json: Record<string, unknown>;
  decision: "pending" | "approved" | "rejected";
  reviewer_note?: string | null;
  created_at: string;
}

interface LiveEvent {
  timestamp: string;
  mission_id: string;
  iteration: number;
  node: string;
  event: string;
  summary: string;
}

const PIPELINE_NODES = [
  { id: "principal_researcher", label: "Principal" },
  { id: "literature_scout", label: "Literature" },
  { id: "math_control_specialist", label: "Math/Control" },
  { id: "approval_gate", label: "Approval" },
  { id: "coding_experiment_agent", label: "Experiment" },
  { id: "adversarial_reviewer", label: "Adversarial" },
  { id: "independent_verifier", label: "Verifier" },
  { id: "research_librarian", label: "Librarian" },
] as const;

const EPISTEMIC_STATUSES = [
  "all",
  "established_fact",
  "published_finding",
  "mathematical_deduction",
  "computational_result",
  "hypothesis",
  "speculation",
] as const;

export default function App(): React.ReactElement {
  const [telemetry, setTelemetry] = useState<Telemetry | null>(null);
  const [missions, setMissions] = useState<Mission[]>([]);
  const [selectedMissionId, setSelectedMissionId] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<"investigation" | "approvals" | "claims">(
    "investigation"
  );

  // Selected mission detail state
  const [missionDetail, setMissionDetail] = useState<Mission | null>(null);
  const [iterations, setIterations] = useState<IterationEntry[]>([]);
  const [experiments, setExperiments] = useState<ExperimentRecord[]>([]);
  const [claims, setClaims] = useState<ClaimRecord[]>([]);
  const [allApprovals, setAllApprovals] = useState<ApprovalRecord[]>([]);
  const [failedExperiments, setFailedExperiments] = useState<ExperimentRecord[]>([]);
  const [liveEvents, setLiveEvents] = useState<LiveEvent[]>([]);

  // Filter & UI state
  const [claimFilter, setClaimFilter] = useState<string>("all");
  const [copiedKey, setCopiedKey] = useState<string | null>(null);
  const [reviewerNotes, setReviewerNotes] = useState<Record<string, string>>({});
  const [errorBanner, setErrorBanner] = useState<string | null>(null);

  // New mission form state
  const [newTitle, setNewTitle] = useState("");
  const [newObjective, setNewObjective] = useState("");
  const [newDomain, setNewDomain] = useState<"ml_cs_math" | "robotics_control">("ml_cs_math");
  const [newMaxIter, setNewMaxIter] = useState(4);
  const [newUseGpu, setNewUseGpu] = useState(false);
  const [newAllowOpenHands, setNewAllowOpenHands] = useState(false);
  const [newRequireApproval, setNewRequireApproval] = useState(false);
  const [newRunNow, setNewRunNow] = useState(true);
  const [creating, setCreating] = useState(false);

  const fetchTelemetry = useCallback(async () => {
    try {
      const resp = await fetch("/api/telemetry");
      if (resp.ok) {
        setTelemetry(await resp.json());
      }
    } catch {
      // Telemetry polling fails silently if server restarts
    }
  }, []);

  const fetchMissionsAndGlobal = useCallback(async () => {
    try {
      const [mResp, aResp, fResp] = await Promise.all([
        fetch("/api/missions?limit=50"),
        fetch("/api/approvals"),
        fetch("/api/experiments?only_failed=true&limit=50"),
      ]);
      if (mResp.ok) {
        const data = await mResp.json();
        const list: Mission[] = data.missions || [];
        setMissions(list);
        if (!selectedMissionId && list.length > 0) {
          setSelectedMissionId(list[0].id);
        }
      }
      if (aResp.ok) {
        const data = await aResp.json();
        setAllApprovals(data.approvals || []);
      }
      if (fResp.ok) {
        const data = await fResp.json();
        setFailedExperiments(data.experiments || []);
      }
    } catch {
      setErrorBanner("Unable to reach Thor Research Lab API.");
    }
  }, [selectedMissionId]);

  const fetchSelectedMission = useCallback(async (missionId: string) => {
    try {
      const resp = await fetch(`/api/missions/${missionId}`);
      if (!resp.ok) return;
      const data = await resp.json();
      setMissionDetail(data.mission);
      setIterations(data.iterations || []);
      setExperiments(data.experiments || []);
      setClaims(data.claims || []);
      if (Array.isArray(data.recent_events)) {
        setLiveEvents(data.recent_events);
      }
      setErrorBanner(null);
    } catch {
      setErrorBanner("Failed to fetch mission details.");
    }
  }, []);

  // Poll telemetry & global mission queue
  useEffect(() => {
    void fetchTelemetry();
    void fetchMissionsAndGlobal();
    const timer = window.setInterval(() => {
      void fetchTelemetry();
      void fetchMissionsAndGlobal();
    }, 5000);
    return () => window.clearInterval(timer);
  }, [fetchTelemetry, fetchMissionsAndGlobal]);

  // Fetch selected mission & open live SSE stream
  useEffect(() => {
    if (!selectedMissionId) return;
    setLiveEvents([]);
    void fetchSelectedMission(selectedMissionId);

    const es = new EventSource(`/api/missions/${selectedMissionId}/events`);
    const onMessage = (ev: MessageEvent) => {
      try {
        const parsed = JSON.parse(ev.data) as LiveEvent;
        setLiveEvents((prev) => [...prev.slice(-149), parsed]);
        if (
          parsed.event === "node_end" ||
          parsed.event === "mission_completed" ||
          parsed.event === "awaiting_approval" ||
          parsed.event === "mission_failed"
        ) {
          void fetchSelectedMission(selectedMissionId);
          void fetchMissionsAndGlobal();
        }
      } catch {
        // Ignore non-JSON keepalives
      }
    };

    es.addEventListener("iteration", onMessage);
    es.addEventListener("node_start", onMessage);
    es.addEventListener("node_end", onMessage);
    es.addEventListener("awaiting_approval", onMessage);
    es.addEventListener("mission_completed", onMessage);
    es.addEventListener("mission_started", onMessage);
    es.addEventListener("mission_failed", onMessage);
    es.addEventListener("iteration_advance", onMessage);
    es.onmessage = onMessage;

    return () => {
      es.close();
    };
  }, [selectedMissionId, fetchSelectedMission, fetchMissionsAndGlobal]);

  const handleCreateMission = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newTitle.trim() || !newObjective.trim()) return;
    setCreating(true);
    setErrorBanner(null);
    try {
      const resp = await fetch("/api/missions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          title: newTitle.trim(),
          objective: newObjective.trim(),
          domain: newDomain,
          max_iterations: newMaxIter,
          use_gpu: newUseGpu,
          allow_openhands: newAllowOpenHands,
          require_approval_each_iter: newRequireApproval,
          run_now: newRunNow,
        }),
      });
      if (!resp.ok) {
        const text = await resp.text();
        setErrorBanner(`Create failed: ${text}`);
        return;
      }
      const data = await resp.json();
      setNewTitle("");
      setNewObjective("");
      await fetchMissionsAndGlobal();
      if (data.mission?.id) {
        setSelectedMissionId(data.mission.id);
      }
    } finally {
      setCreating(false);
    }
  };

  const handleMissionAction = async (missionId: string, action: "run" | "pause") => {
    await fetch(`/api/missions/${missionId}/${action}`, { method: "POST" });
    await fetchMissionsAndGlobal();
    if (missionId === selectedMissionId) {
      await fetchSelectedMission(missionId);
    }
  };

  const handleApprovalDecision = async (
    approvalId: string,
    decision: "approved" | "rejected"
  ) => {
    const note = reviewerNotes[approvalId] || "";
    await fetch(`/api/approvals/${approvalId}/decide`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        decision,
        reviewer_note: note,
        auto_resume: decision === "approved",
      }),
    });
    await fetchMissionsAndGlobal();
    if (selectedMissionId) {
      await fetchSelectedMission(selectedMissionId);
    }
  };

  const copyProvenance = (key: string, value: string) => {
    void navigator.clipboard?.writeText(value);
    setCopiedKey(key);
    window.setTimeout(() => setCopiedKey(null), 1800);
  };

  const activeNodeId = useMemo(() => {
    if (liveEvents.length > 0) {
      return liveEvents[liveEvents.length - 1].node;
    }
    if (iterations.length > 0) {
      return iterations[iterations.length - 1].node_name;
    }
    return null;
  }, [liveEvents, iterations]);

  const completedNodes = useMemo(() => {
    const set = new Set<string>();
    for (const it of iterations) set.add(it.node_name);
    for (const ev of liveEvents) {
      if (ev.event === "node_end" || ev.event === "history" || ev.event === "mission_completed") {
        set.add(ev.node);
      }
    }
    return set;
  }, [iterations, liveEvents]);

  const pendingApprovals = useMemo(
    () => allApprovals.filter((a) => a.decision === "pending"),
    [allApprovals]
  );

  const filteredClaims = useMemo(() => {
    if (claimFilter === "all") return claims;
    return claims.filter((c) => c.status === claimFilter);
  }, [claims, claimFilter]);

  // Memory bar metrics
  const mem = telemetry?.memory;
  const totalGib = mem?.total_gib || 122;
  const usedGib = mem?.used_gib || 0;
  const ceilingGib = mem?.ceiling_gib || 98;
  const usedBarPct = Math.min(100, (usedGib / Math.max(totalGib, 1)) * 100);
  const ceilingMarkerPct = Math.min(100, (ceilingGib / Math.max(totalGib, 1)) * 100);

  const activeModelNames = useMemo(() => {
    const backends = telemetry?.router?.status?.backends;
    if (!backends) return [];
    return Object.entries(backends)
      .filter(([, b]) => b?.healthy || b?.loaded)
      .map(([name, b]) => `${name}: ${b?.model_id || "ready"}`);
  }, [telemetry]);

  return (
    <div className="console-shell">
      {/* Top Jetson AGX Thor Hardware Telemetry Bar */}
      <header className="thor-bar">
        <div className="brand">
          <span className="brand-dot" />
          <div>
            <div className="brand-title">THOR RESEARCH LAB</div>
            <div className="brand-sub">NVIDIA Jetson AGX Thor · Autonomous Scientific Console</div>
          </div>
        </div>

        <div className="telemetry-group">
          <div className="mem-widget">
            <div className="mem-header">
              <span>Unified RAM</span>
              <span className={mem && !mem.within_ceiling ? "text-danger" : "text-mono"}>
                {usedGib.toFixed(1)} / {totalGib.toFixed(0)} GiB
                <span className="muted"> (ceil {ceilingGib.toFixed(0)} GiB)</span>
              </span>
            </div>
            <div className="mem-track" title={`Ceiling marker at ${ceilingGib} GiB`}>
              <div
                className={`mem-fill ${
                  usedGib > ceilingGib ? "danger" : usedGib > ceilingGib * 0.85 ? "warn" : "ok"
                }`}
                style={{ width: `${usedBarPct}%` }}
              />
              <div
                className="mem-ceiling-marker"
                style={{ left: `${ceilingMarkerPct}%` }}
                title={`${ceilingGib} GiB Safety Ceiling`}
              />
            </div>
          </div>

          <div className="metric-pill">
            <span className="metric-label">GPU</span>
            <span className="metric-val text-mono">
              {telemetry?.gpu?.available
                ? `${telemetry.gpu.util_pct ?? "--"}% · ${telemetry.gpu.temp_c ?? "--"}°C · ${
                    telemetry.gpu.power_w ?? "--"
                  }W`
                : "Offline"}
            </span>
          </div>

          <div className="metric-pill">
            <span className="metric-label">Power</span>
            <span className="metric-val">{telemetry?.nvpmodel?.mode || "MAXN"}</span>
          </div>

          <div className="metric-pill">
            <span className="metric-label">Router</span>
            <span className={`status-dot ${telemetry?.router?.online ? "online" : "offline"}`} />
            <span className="metric-val">
              {telemetry?.router?.online
                ? activeModelNames[0] || "Online"
                : "Offline"}
            </span>
          </div>

          <div className="metric-pill">
            <span className="metric-label">OpenHands</span>
            <span
              className={`status-dot ${telemetry?.openhands?.online ? "online" : "offline"}`}
            />
            <span className="metric-val">
              {telemetry?.openhands?.online ? "Online" : "Offline"}
            </span>
          </div>
        </div>
      </header>

      {errorBanner && <div className="error-banner">{errorBanner}</div>}

      <div className="workspace-grid">
        {/* Left Sidebar: Mission Launcher + Queue */}
        <aside className="sidebar">
          <section className="panel launcher-panel">
            <h2>Launch Mission</h2>
            <form onSubmit={handleCreateMission} className="mission-form">
              <input
                type="text"
                placeholder="Mission title..."
                value={newTitle}
                onChange={(e) => setNewTitle(e.target.value)}
                required
              />
              <textarea
                rows={3}
                placeholder="Falsifiable scientific objective (equations, baselines, constraints)..."
                value={newObjective}
                onChange={(e) => setNewObjective(e.target.value)}
                required
              />
              <div className="form-row">
                <select
                  value={newDomain}
                  onChange={(e) =>
                    setNewDomain(e.target.value as "ml_cs_math" | "robotics_control")
                  }
                >
                  <option value="ml_cs_math">AI/ML, Math &amp; Algorithms</option>
                  <option value="robotics_control">Robotics &amp; Control Systems</option>
                </select>
                <label className="inline-num">
                  Iters
                  <input
                    type="number"
                    min={1}
                    max={20}
                    value={newMaxIter}
                    onChange={(e) => setNewMaxIter(Number(e.target.value))}
                  />
                </label>
              </div>
              <div className="checkbox-row">
                <label>
                  <input
                    type="checkbox"
                    checked={newUseGpu}
                    onChange={(e) => setNewUseGpu(e.target.checked)}
                  />
                  GPU
                </label>
                <label>
                  <input
                    type="checkbox"
                    checked={newAllowOpenHands}
                    onChange={(e) => setNewAllowOpenHands(e.target.checked)}
                  />
                  Allow OpenHands
                </label>
                <label>
                  <input
                    type="checkbox"
                    checked={newRequireApproval}
                    onChange={(e) => setNewRequireApproval(e.target.checked)}
                  />
                  Gate every iter
                </label>
                <label>
                  <input
                    type="checkbox"
                    checked={newRunNow}
                    onChange={(e) => setNewRunNow(e.target.checked)}
                  />
                  Run now
                </label>
              </div>
              <button type="submit" className="btn-primary" disabled={creating}>
                {creating ? "Queueing..." : "Create Mission"}
              </button>
            </form>
          </section>

          <section className="panel queue-panel">
            <div className="panel-head">
              <h2>Mission Queue ({missions.length})</h2>
            </div>
            <div className="mission-list">
              {missions.length === 0 && (
                <div className="empty-state">No missions queued yet. Launch one above.</div>
              )}
              {missions.map((m) => (
                <div
                  key={m.id}
                  className={`mission-card ${selectedMissionId === m.id ? "selected" : ""}`}
                  onClick={() => setSelectedMissionId(m.id)}
                >
                  <div className="mission-card-top">
                    <span className={`badge status-${m.status}`}>{m.status}</span>
                    <span className="text-mono muted">
                      {m.current_iteration}/{m.max_iterations}
                    </span>
                  </div>
                  <div className="mission-card-title">{m.title}</div>
                  <div className="mission-card-footer">
                    <span className="domain-tag">{m.domain}</span>
                    <div className="card-actions" onClick={(e) => e.stopPropagation()}>
                      {m.status !== "running" ? (
                        <button
                          className="btn-xs"
                          onClick={() => void handleMissionAction(m.id, "run")}
                        >
                          Run
                        </button>
                      ) : (
                        <button
                          className="btn-xs btn-warn"
                          onClick={() => void handleMissionAction(m.id, "pause")}
                        >
                          Pause
                        </button>
                      )}
                    </div>
                  </div>
                </div>
              ))}
            </div>
          </section>
        </aside>

        {/* Main Workspace */}
        <main className="main-content">
          <nav className="tab-bar">
            <button
              className={activeTab === "investigation" ? "tab active" : "tab"}
              onClick={() => setActiveTab("investigation")}
            >
              LangGraph Investigation
            </button>
            <button
              className={activeTab === "approvals" ? "tab active" : "tab"}
              onClick={() => setActiveTab("approvals")}
            >
              Human Approval Queue
              {pendingApprovals.length > 0 && (
                <span className="count-pill">{pendingApprovals.length}</span>
              )}
            </button>
            <button
              className={activeTab === "claims" ? "tab active" : "tab"}
              onClick={() => setActiveTab("claims")}
            >
              Epistemic Claim Ledger ({claims.length})
            </button>
          </nav>

          {/* TAB 1: Live LangGraph Investigation */}
          {activeTab === "investigation" && (
            <div className="tab-body">
              {!missionDetail ? (
                <div className="panel empty-state">
                  Select a mission from the sidebar or launch a new investigation.
                </div>
              ) : (
                <>
                  <section className="panel mission-header-panel">
                    <div className="mission-header-top">
                      <div>
                        <h1>{missionDetail.title}</h1>
                        <div className="meta-line text-mono">
                          <span>ID: {missionDetail.id}</span>
                          <span>Domain: {missionDetail.domain}</span>
                          <span>
                            Iter: {missionDetail.current_iteration}/{missionDetail.max_iterations}
                          </span>
                        </div>
                      </div>
                      <span className={`badge badge-lg status-${missionDetail.status}`}>
                        {missionDetail.status}
                      </span>
                    </div>
                    <p className="objective-text">{missionDetail.objective}</p>

                    {/* 8-Node LangGraph Visual Progression */}
                    <div className="graph-stepper">
                      {PIPELINE_NODES.map((node, idx) => {
                        const isActive = activeNodeId === node.id;
                        const isDone = completedNodes.has(node.id);
                        const isAwaiting =
                          node.id === "approval_gate" &&
                          missionDetail.status === "awaiting_approval";
                        return (
                          <React.Fragment key={node.id}>
                            <div
                              className={`graph-node ${
                                isAwaiting
                                  ? "awaiting"
                                  : isActive
                                  ? "active"
                                  : isDone
                                  ? "done"
                                  : ""
                              }`}
                            >
                              <span className="node-index">{idx + 1}</span>
                              <span className="node-label">{node.label}</span>
                            </div>
                            {idx < PIPELINE_NODES.length - 1 && (
                              <span className="graph-arrow">→</span>
                            )}
                          </React.Fragment>
                        );
                      })}
                    </div>
                  </section>

                  <div className="two-col">
                    {/* Live Trace Log */}
                    <section className="panel">
                      <h2>Live Trace &amp; Node Events</h2>
                      <div className="trace-log text-mono">
                        {liveEvents.length === 0 && iterations.length === 0 && (
                          <div className="empty-state">Waiting for LangGraph events...</div>
                        )}
                        {(liveEvents.length > 0
                          ? liveEvents
                          : iterations.map((it) => ({
                              timestamp: it.created_at,
                              mission_id: it.mission_id,
                              iteration: it.iteration,
                              node: it.node_name,
                              event: "history",
                              summary: it.summary,
                            }))
                        ).map((ev, i) => (
                          <div key={`${ev.timestamp}-${i}`} className="trace-row">
                            <span className="trace-iter">I{ev.iteration}</span>
                            <span className="trace-node">{ev.node}</span>
                            <span className="trace-summary">{ev.summary}</span>
                          </div>
                        ))}
                      </div>
                    </section>

                    {/* Experiments, Provenance & Inline Plots */}
                    <section className="panel">
                      <h2>Sandbox Experiments &amp; Provenance ({experiments.length})</h2>
                      <div className="exp-list">
                        {experiments.length === 0 && (
                          <div className="empty-state">No sandbox runs recorded yet.</div>
                        )}
                        {experiments.map((exp) => (
                          <article key={exp.id} className="exp-card">
                            <div className="exp-card-head">
                              <span className={exp.success ? "badge status-completed" : "badge status-failed"}>
                                {exp.success ? "PASS" : `FAIL (${exp.exit_code})`}
                              </span>
                              <strong>{exp.title || exp.id}</strong>
                              <span className="text-mono muted">
                                {exp.duration_sec.toFixed(2)}s · {exp.execution_mode}
                              </span>
                            </div>

                            <div className="provenance-row">
                              <button
                                className="prov-chip text-mono"
                                onClick={() => copyProvenance(`run-${exp.id}`, exp.id)}
                                title="Copy Run ID"
                              >
                                run:{exp.id.slice(0, 12)}
                                {copiedKey === `run-${exp.id}` ? " ✓" : ""}
                              </button>
                              {exp.code_sha256 && (
                                <button
                                  className="prov-chip text-mono"
                                  onClick={() => copyProvenance(`sha-${exp.id}`, exp.code_sha256)}
                                  title="Copy Code SHA-256"
                                >
                                  sha:{exp.code_sha256.slice(0, 10)}
                                  {copiedKey === `sha-${exp.id}` ? " ✓" : ""}
                                </button>
                              )}
                              {exp.git_commit && (
                                <button
                                  className="prov-chip text-mono"
                                  onClick={() =>
                                    copyProvenance(`git-${exp.id}`, exp.git_commit || "")
                                  }
                                  title="Copy Git Commit"
                                >
                                  git:{exp.git_commit.slice(0, 10)}
                                  {copiedKey === `git-${exp.id}` ? " ✓" : ""}
                                </button>
                              )}
                            </div>

                            {exp.metrics_json && Object.keys(exp.metrics_json).length > 0 && (
                              <pre className="metrics-box text-mono">
                                {JSON.stringify(exp.metrics_json, null, 2)}
                              </pre>
                            )}

                            {exp.plot_urls && exp.plot_urls.length > 0 && (
                              <div className="plot-grid">
                                {exp.plot_urls.map((url) => (
                                  <a key={url} href={url} target="_blank" rel="noreferrer">
                                    <img
                                      src={url}
                                      alt={`Experiment plot for ${exp.id}`}
                                      className="exp-plot"
                                      loading="lazy"
                                    />
                                  </a>
                                ))}
                              </div>
                            )}
                          </article>
                        ))}
                      </div>
                    </section>
                  </div>

                  {missionDetail.final_report_md && (
                    <section className="panel">
                      <h2>Final Epistemic Research Report</h2>
                      <pre className="report-box">{missionDetail.final_report_md}</pre>
                    </section>
                  )}
                </>
              )}
            </div>
          )}

          {/* TAB 2: Human Approval Queue */}
          {activeTab === "approvals" && (
            <div className="tab-body">
              <section className="panel">
                <h2>Human-in-the-Loop Approval Gate ({allApprovals.length})</h2>
                {allApprovals.length === 0 && (
                  <div className="empty-state">
                    No approval requests recorded. GPU sweeps and OpenHands edits appear here.
                  </div>
                )}
                <div className="approval-list">
                  {allApprovals.map((ap) => {
                    const displayPayload = Object.fromEntries(
                      Object.entries(ap.payload_json || {}).filter(
                        ([key]) => key !== "resume_state"
                      )
                    );
                    return (
                      <div key={ap.id} className={`approval-card decision-${ap.decision}`}>
                        <div className="approval-head">
                          <span className={`badge decision-${ap.decision}`}>{ap.decision}</span>
                          <strong className="text-mono">{ap.action_type}</strong>
                          <span className="text-mono muted">
                            mission:{ap.mission_id.slice(0, 10)} · iter {ap.iteration}
                          </span>
                        </div>
                        <p>{ap.description}</p>
                        {Object.keys(displayPayload).length > 0 && (
                          <pre className="metrics-box text-mono">
                            {JSON.stringify(displayPayload, null, 2)}
                          </pre>
                        )}
                        {ap.decision === "pending" ? (
                          <div className="approval-controls">
                            <input
                              type="text"
                              placeholder="Optional reviewer note..."
                              value={reviewerNotes[ap.id] || ""}
                              onChange={(e) =>
                                setReviewerNotes((prev) => ({ ...prev, [ap.id]: e.target.value }))
                              }
                            />
                            <button
                              className="btn-approve"
                              onClick={() => void handleApprovalDecision(ap.id, "approved")}
                            >
                              Approve &amp; Resume
                            </button>
                            <button
                              className="btn-reject"
                              onClick={() => void handleApprovalDecision(ap.id, "rejected")}
                            >
                              Reject
                            </button>
                          </div>
                        ) : (
                          ap.reviewer_note && (
                            <div className="muted">Reviewer note: {ap.reviewer_note}</div>
                          )
                        )}
                      </div>
                    );
                  })}
                </div>
              </section>
            </div>
          )}

          {/* TAB 3: Epistemic Claim Ledger + Failed Experiments */}
          {activeTab === "claims" && (
            <div className="tab-body">
              <section className="panel">
                <div className="panel-head">
                  <h2>Epistemic Claim Ledger ({filteredClaims.length})</h2>
                  <div className="filter-pills">
                    {EPISTEMIC_STATUSES.map((st) => (
                      <button
                        key={st}
                        className={claimFilter === st ? "pill active" : "pill"}
                        onClick={() => setClaimFilter(st)}
                      >
                        {st.replaceAll("_", " ")}
                      </button>
                    ))}
                  </div>
                </div>

                {filteredClaims.length === 0 && (
                  <div className="empty-state">No claims matching filter for this mission.</div>
                )}

                <div className="claim-list">
                  {filteredClaims.map((claim) => (
                    <article key={claim.id} className="claim-card">
                      <div className="claim-head">
                        <span className={`ep-badge ep-${claim.status}`}>
                          {claim.status.replaceAll("_", " ")}
                        </span>
                        <span className="text-mono">
                          conf {(claim.confidence * 100).toFixed(0)}%
                        </span>
                        <span className={claim.verified ? "verified-yes" : "verified-no"}>
                          {claim.verified ? "VERIFIED" : "UNVERIFIED"}
                        </span>
                      </div>
                      <p className="claim-statement">{claim.statement}</p>
                      <div className="provenance-row">
                        {(claim.provenance_json || []).map((prov) => (
                          <span key={prov} className="prov-chip text-mono">
                            {prov}
                          </span>
                        ))}
                      </div>
                      {claim.critique_notes && (
                        <div className="critique-note">{claim.critique_notes}</div>
                      )}
                    </article>
                  ))}
                </div>
              </section>

              <section className="panel">
                <h2>Failed Experiments &amp; Negative Results ({failedExperiments.length})</h2>
                {failedExperiments.length === 0 ? (
                  <div className="empty-state">No failed experiments recorded.</div>
                ) : (
                  <div className="failed-list">
                    {failedExperiments.map((exp) => (
                      <div key={exp.id} className="failed-card">
                        <div className="exp-card-head">
                          <span className="badge status-failed">exit {exp.exit_code}</span>
                          <strong>{exp.title || exp.id}</strong>
                          <span className="text-mono muted">
                            mission:{exp.mission_id.slice(0, 10)} · iter {exp.iteration}
                          </span>
                        </div>
                        <pre className="stderr-box text-mono">
                          {exp.stderr_tail || "No stderr captured."}
                        </pre>
                      </div>
                    ))}
                  </div>
                )}
              </section>
            </div>
          )}
        </main>
      </div>
    </div>
  );
}
