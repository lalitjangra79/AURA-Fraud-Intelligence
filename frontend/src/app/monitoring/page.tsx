"use client";

import { useEffect, useRef, useState } from "react";

type Connection = "connecting" | "open" | "reconnecting" | "closed";

const MAX_BACKOFF_MS = 15000;

export default function MonitoringPage() {
  const [status, setStatus] = useState("stopped");
  const [processed, setProcessed] = useState(0);
  const [alerts, setAlerts] = useState(0);
  const [events, setEvents] = useState<any[]>([]);
  const [lastError, setLastError] = useState<string | null>(null);
  const [connection, setConnection] = useState<Connection>("connecting");
  const [attempt, setAttempt] = useState(0);
  const apiBase = process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://127.0.0.1:8000";

  useEffect(() => {
    let disposed = false;
    let ws: WebSocket | null = null;
    let timer: ReturnType<typeof setTimeout> | null = null;
    let attemptCount = 0;

    // The socket only streams deltas, so refetch the authoritative counters after
    // every (re)connect to pick up anything missed while disconnected.
    const resync = () => {
      fetch(`${apiBase}/api/simulation/status`)
        .then((r) => r.json())
        .then((data) => {
          if (disposed) return;
          setStatus(data.status);
          setProcessed(data.processed);
          setAlerts(data.alerts);
          setLastError(data.last_error ?? null);
        })
        .catch((err) => {
          // Do not flip the UI to "unreachable" just because a resync failed.
          console.warn("Could not resync simulation status", err);
        });
    };

    const connect = () => {
      if (disposed) return;
      const wsUrl = apiBase.replace("http", "ws") + "/ws/simulation";
      setConnection(attemptCount === 0 ? "connecting" : "reconnecting");
      ws = new WebSocket(wsUrl);

      ws.onopen = () => {
        attemptCount = 0;
        setAttempt(0);
        setConnection("open");
        resync();
      };

      ws.onmessage = (event) => {
        const data = JSON.parse(event.data);
        if (data.type === "transaction") {
          setProcessed(data.processed);
          setAlerts(data.alerts);
          setEvents((prev) => [data, ...prev].slice(0, 20));
        }
        if (data.type === "stopped") setStatus("stopped");
        if (data.type === "error") {
          setStatus("stopped");
          setLastError(data.message);
        }
      };

      ws.onclose = () => {
        if (disposed) return;
        attemptCount += 1;
        setAttempt(attemptCount);
        setConnection("reconnecting");
        const backoff = Math.min(1000 * 2 ** (attemptCount - 1), MAX_BACKOFF_MS);
        // Jitter avoids every tab reconnecting on the same tick.
        const delay = backoff / 2 + Math.random() * (backoff / 2);
        timer = setTimeout(connect, delay);
      };

      ws.onerror = () => {
        ws?.close();
      };
    };

    resync();
    connect();

    return () => {
      disposed = true;
      if (timer) clearTimeout(timer);
      ws?.close();
      setConnection("closed");
    };
  }, [apiBase]);

  async function start() {
    setLastError(null);
    try {
      const res = await fetch(`${apiBase}/api/simulation/start`, { method: "POST" });
      if (!res.ok) {
        setLastError(`Failed to start simulation (${res.status}).`);
        return;
      }
      setStatus("running");
    } catch {
      setLastError("Could not reach the API to start the simulation.");
    }
  }

  async function stop() {
    try {
      const res = await fetch(`${apiBase}/api/simulation/stop`, { method: "POST" });
      if (!res.ok) {
        setLastError(`Failed to stop simulation (${res.status}).`);
        return;
      }
      setStatus("stopped");
    } catch {
      setLastError("Could not reach the API to stop the simulation.");
    }
  }

  return (
    <div className="space-y-4">
      <div className="flex items-center gap-3">
        <h1 className="text-2xl font-semibold">Live Monitoring</h1>
        <ConnectionBadge connection={connection} attempt={attempt} />
      </div>
      <div className="flex gap-2">
        <button
          className="rounded bg-cyan-600 px-4 py-2 disabled:opacity-50"
          onClick={start}
          disabled={status === "running"}
        >
          Start Simulation
        </button>
        <button
          className="rounded border border-slate-700 px-4 py-2 disabled:opacity-50"
          onClick={stop}
          disabled={status !== "running"}
        >
          Stop
        </button>
      </div>
      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        <Card label="Status" value={status} />
        <Card label="Processed" value={processed} />
        <Card label="Alerts" value={alerts} />
      </div>
      {lastError ? (
        <div className="rounded border border-rose-800 bg-rose-950/40 p-3 text-sm text-rose-300">
          {lastError}
        </div>
      ) : null}
      <div className="rounded border border-slate-800 bg-slate-900 p-4">
        <h2 className="mb-2 text-lg font-medium">Recent Simulated Transactions</h2>
        <div className="space-y-2 text-sm">
          {events.map((e, i) => (
            <div key={i} className="border-b border-slate-800 pb-2">
              Simulated transaction: {e.prediction?.predicted_class ?? "unknown"} (p=
              {e.prediction?.fraud_probability?.toFixed?.(4) ?? "n/a"})
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

function ConnectionBadge({ connection, attempt }: { connection: Connection; attempt: number }) {
  const styles: Record<Connection, string> = {
    open: "border-emerald-700 bg-emerald-950/40 text-emerald-300",
    connecting: "border-amber-700 bg-amber-950/40 text-amber-300",
    reconnecting: "border-amber-700 bg-amber-950/40 text-amber-300",
    closed: "border-slate-700 bg-slate-900 text-slate-400",
  };
  const labels: Record<Connection, string> = {
    open: "Live",
    connecting: "Connecting…",
    reconnecting: attempt > 0 ? `Reconnecting (attempt ${attempt})…` : "Reconnecting…",
    closed: "Disconnected",
  };
  return (
    <span className={`rounded-full border px-3 py-1 text-xs ${styles[connection]}`}>
      {labels[connection]}
    </span>
  );
}

function Card({ label, value }: { label: string; value: string | number }) {
  return (
    <div className="rounded border border-slate-800 bg-slate-900 p-4">
      <div className="text-sm text-slate-400">{label}</div>
      <div className="mt-1 text-2xl font-semibold text-cyan-400">{value}</div>
    </div>
  );
}
