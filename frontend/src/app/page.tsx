"use client";

import { useEffect, useState } from "react";
import { apiFetch } from "@/lib/api";

type Health = { status: string; model_loaded: boolean; model_version: string | null };
type Monitoring = { total_transactions: number; fraud_predictions: number; fraud_prediction_rate: number };
type Metrics = { historical_test_evaluation?: { ranking_metrics?: { average_precision?: number; roc_auc?: number } } };

export default function OverviewPage() {
  const [health, setHealth] = useState<Health | null>(null);
  const [monitoring, setMonitoring] = useState<Monitoring | null>(null);
  const [metrics, setMetrics] = useState<Metrics | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    Promise.all([
      apiFetch<Health>("/api/health"),
      apiFetch<Monitoring>("/api/monitoring/health"),
      apiFetch<Metrics>("/api/models/metrics"),
    ])
      .then(([h, m, met]) => {
        setHealth(h);
        setMonitoring(m);
        setMetrics(met);
      })
      .catch((e) => setError(String(e)));
  }, []);

  if (error) return <div className="text-red-400">{error}</div>;
  if (!health || !monitoring) return <div>Loading...</div>;

  const historicalAp = metrics?.historical_test_evaluation?.ranking_metrics?.average_precision;

  return (
    <div className="space-y-6">
      <h1 className="text-2xl font-semibold">Overview</h1>
      <div className="grid grid-cols-1 gap-4 md:grid-cols-4">
        <Card label="Total Transactions" value={monitoring.total_transactions} />
        <Card label="Fraud Predictions" value={monitoring.fraud_predictions} />
        <Card label="Fraud Prediction Rate" value={monitoring.fraud_prediction_rate.toFixed(4)} />
        <Card label="Model Version" value={health.model_version ?? "unknown"} />
      </div>
      <div className="rounded border border-slate-800 bg-slate-900 p-4">
        <h2 className="mb-2 text-lg font-medium">Historical Test Evaluation (not live)</h2>
        <p className="text-sm text-slate-300">
          Test Average Precision: {historicalAp?.toFixed(6) ?? "n/a"}
        </p>
        <p className="text-sm text-slate-400">
          These metrics come from the frozen Phase 7 evaluation and are not live performance.
        </p>
      </div>
      <div className="rounded border border-slate-800 bg-slate-900 p-4">
        <h2 className="mb-2 text-lg font-medium">Recent Alerts</h2>
        <RecentAlerts />
      </div>
    </div>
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

function RecentAlerts() {
  const [alerts, setAlerts] = useState<any[]>([]);
  useEffect(() => {
    apiFetch<{ items: any[] }>("/api/alerts?page_size=5")
      .then((d) => setAlerts(d.items))
      .catch(() => setAlerts([]));
  }, []);
  if (!alerts.length) return <div className="text-slate-400">No alerts yet.</div>;
  return (
    <table className="w-full text-sm">
      <thead>
        <tr className="text-slate-400">
          <th className="text-left">Alert ID</th>
          <th className="text-left">Transaction</th>
          <th className="text-left">Probability</th>
          <th className="text-left">Status</th>
        </tr>
      </thead>
      <tbody>
        {alerts.map((a) => (
          <tr key={a.id} className="border-t border-slate-800">
            <td>{a.id}</td>
            <td>{a.transaction_id}</td>
            <td>{a.fraud_probability.toFixed(4)}</td>
            <td>{a.status}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}
