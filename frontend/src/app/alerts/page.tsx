"use client";

import { useEffect, useState } from "react";
import { apiFetch } from "@/lib/api";

export default function AlertsPage() {
  const [alerts, setAlerts] = useState<any[]>([]);

  const load = () => {
    apiFetch<{ items: any[] }>("/api/alerts?page_size=50")
      .then((d) => setAlerts(d.items))
      .catch(() => setAlerts([]));
  };

  useEffect(load, []);

  async function updateStatus(id: number, status: string) {
    await fetch(`${process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://127.0.0.1:8000"}/api/alerts/${id}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ status }),
    });
    load();
  }

  return (
    <div className="space-y-4">
      <h1 className="text-2xl font-semibold">Fraud Alerts</h1>
      <div className="overflow-x-auto rounded border border-slate-800">
        <table className="w-full text-sm">
          <thead className="bg-slate-900 text-slate-400">
            <tr>
              <th className="p-2 text-left">Alert ID</th>
              <th className="p-2 text-left">Transaction</th>
              <th className="p-2 text-left">Probability</th>
              <th className="p-2 text-left">Severity</th>
              <th className="p-2 text-left">Status</th>
              <th className="p-2 text-left">Created</th>
            </tr>
          </thead>
          <tbody>
            {alerts.map((a) => (
              <tr key={a.id} className="border-t border-slate-800">
                <td className="p-2">{a.id}</td>
                <td className="p-2">{a.transaction_id}</td>
                <td className="p-2">{a.fraud_probability.toFixed(4)}</td>
                <td className="p-2">{a.severity}</td>
                <td className="p-2">
                  <select
                    value={a.status}
                    onChange={(e) => updateStatus(a.id, e.target.value)}
                    className="rounded border border-slate-700 bg-slate-900 px-2 py-1"
                  >
                    <option>Open</option>
                    <option>Investigating</option>
                    <option>Resolved</option>
                  </select>
                </td>
                <td className="p-2">{a.created_at}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
