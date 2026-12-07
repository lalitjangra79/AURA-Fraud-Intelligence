"use client";

import { useState } from "react";

const API_BASE = process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://127.0.0.1:8000";

export default function BatchPage() {
  const [result, setResult] = useState<any>(null);
  const [error, setError] = useState<string | null>(null);

  async function onSubmit(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = event.currentTarget;
    const file = (form.elements.namedItem("file") as HTMLInputElement)?.files?.[0];
    if (!file) return;
    const body = new FormData();
    body.append("file", file);
    setError(null);
    const res = await fetch(`${API_BASE}/api/predict/batch`, { method: "POST", body });
    if (!res.ok) {
      setError(await res.text());
      return;
    }
    setResult(await res.json());
  }

  function download() {
    if (!result?.download_csv) return;
    const blob = new Blob([result.download_csv], { type: "text/csv" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "predictions.csv";
    a.click();
    URL.revokeObjectURL(url);
  }

  return (
    <div className="space-y-4">
      <h1 className="text-2xl font-semibold">Batch Prediction</h1>
      <form onSubmit={onSubmit} className="space-y-2">
        <input name="file" type="file" accept=".csv" className="block" />
        <button className="rounded bg-cyan-600 px-4 py-2" type="submit">
          Upload and Score
        </button>
      </form>
      {error && <div className="text-red-400">{error}</div>}
      {result && (
        <div className="rounded border border-slate-800 bg-slate-900 p-4 text-sm">
          <p>Total: {result.total}</p>
          <p>Fraud: {result.fraud_count}</p>
          <p>Legitimate: {result.legitimate_count}</p>
          <p>Processing time: {result.processing_time_ms.toFixed(2)} ms</p>
          <button className="mt-2 rounded border border-slate-700 px-3 py-1" onClick={download}>
            Download CSV
          </button>
        </div>
      )}
    </div>
  );
}
