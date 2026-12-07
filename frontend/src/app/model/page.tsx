"use client";

import { useEffect, useState } from "react";
import { apiFetch } from "@/lib/api";

export default function ModelPage() {
  const [metrics, setMetrics] = useState<any>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    apiFetch<any>("/api/models/metrics")
      .then(setMetrics)
      .catch((e) => setError(String(e)));
  }, []);

  if (error) return <div className="text-red-400">{error}</div>;
  if (!metrics) return <div>Loading...</div>;

  const hist = metrics.historical_test_evaluation ?? {};
  const ranking = hist.ranking_metrics ?? {};
  const threshold = hist.threshold_metrics_at_frozen_threshold ?? {};
  const cm = hist.confusion_matrix ?? {};

  return (
    <div className="space-y-4">
      <h1 className="text-2xl font-semibold">Model Intelligence</h1>
      <div className="rounded border border-slate-800 bg-slate-900 p-4">
        <p className="text-sm text-slate-400">Selected model: XGBoost</p>
        <p className="text-sm text-slate-400">Model version: {metrics.model_version}</p>
        <p className="text-sm text-slate-400">Frozen threshold: {metrics.frozen_threshold}</p>
      </div>
      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        <Card label="Test AP" value={ranking.average_precision?.toFixed(6) ?? "n/a"} />
        <Card label="Test ROC-AUC" value={ranking.roc_auc?.toFixed(6) ?? "n/a"} />
        <Card label="Test Precision" value={threshold.precision?.toFixed(6) ?? "n/a"} />
        <Card label="Test Recall" value={threshold.recall?.toFixed(6) ?? "n/a"} />
        <Card label="Test F1" value={threshold.f1?.toFixed(6) ?? "n/a"} />
        <Card label="Test Brier" value={hist.calibration?.test_brier_calibrated?.toFixed(6) ?? "n/a"} />
      </div>
      <div className="rounded border border-slate-800 bg-slate-900 p-4 text-sm">
        <p>Confusion matrix: TP {cm.true_positives}, FP {cm.false_positives}, TN {cm.true_negatives}, FN {cm.false_negatives}</p>
        <p className="mt-2 text-slate-400">
          These are historical final test evaluation results, not live performance.
        </p>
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
