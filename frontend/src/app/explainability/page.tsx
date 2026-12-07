"use client";

import { useEffect, useState } from "react";
import { apiFetch } from "@/lib/api";

export default function ExplainabilityPage() {
  const [data, setData] = useState<any>(null);
  const [state, setState] = useState<"loading" | "ready" | "error">("loading");

  useEffect(() => {
    apiFetch<any>("/api/explainability/global")
      .then((payload) => {
        setData(payload);
        setState("ready");
      })
      .catch(() => setState("error"));
  }, []);

  if (state === "loading") return <div className="text-slate-400">Loading…</div>;
  if (state === "error" || !data) {
    return (
      <div className="rounded border border-rose-800 bg-rose-950/40 p-3 text-sm text-rose-300">
        Global explainability is unavailable. The model bundle may not be loaded.
      </div>
    );
  }

  return (
    <div className="space-y-4">
      <h1 className="text-2xl font-semibold">Explainability</h1>
      <p className="text-sm text-slate-400">
        V1–V28 are PCA-transformed variables. No fabricated real-world financial meanings are assigned.
      </p>
      <div className="rounded border border-slate-800 bg-slate-900 p-4">
        <h2 className="mb-2 text-lg font-medium">Global Feature Importance (SHAP)</h2>
        <ul className="space-y-1 text-sm">
          {(data.features ?? []).slice(0, 15).map((f: any) => (
            <li key={f.feature} className="flex justify-between border-b border-slate-800 py-1">
              <span>{f.feature}</span>
              <span className="text-cyan-400">{Number(f.mean_abs_shap).toFixed(4)}</span>
            </li>
          ))}
        </ul>
      </div>
    </div>
  );
}
