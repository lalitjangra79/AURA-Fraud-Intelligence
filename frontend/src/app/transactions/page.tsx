"use client";

import { useEffect, useState } from "react";
import { apiFetch } from "@/lib/api";

const PAGE_SIZE = 20;

export default function TransactionsPage() {
  const [data, setData] = useState<any>(null);
  const [predictedClass, setPredictedClass] = useState("");
  const [page, setPage] = useState(1);

  useEffect(() => {
    const query = predictedClass ? `&predicted_class=${predictedClass}` : "";
    apiFetch<any>(`/api/transactions?page=${page}&page_size=${PAGE_SIZE}${query}`)
      .then(setData)
      .catch(() => setData({ items: [], total: 0 }));
  }, [page, predictedClass]);

  const totalPages = Math.max(1, Math.ceil((data?.total ?? 0) / PAGE_SIZE));
  const canGoPrev = page > 1;
  const canGoNext = page < totalPages;

  return (
    <div className="space-y-4">
      <h1 className="text-2xl font-semibold">Transactions</h1>
      <div className="flex gap-2">
        <select
          className="rounded border border-slate-700 bg-slate-900 px-3 py-2"
          value={predictedClass}
          onChange={(e) => {
            setPage(1);
            setPredictedClass(e.target.value);
          }}
        >
          <option value="">All</option>
          <option value="FRAUD">Fraud</option>
          <option value="LEGITIMATE">Legitimate</option>
        </select>
      </div>
      <div className="overflow-x-auto rounded border border-slate-800">
        <table className="w-full text-sm">
          <thead className="bg-slate-900 text-slate-400">
            <tr>
              <th className="p-2 text-left">ID</th>
              <th className="p-2 text-left">Amount</th>
              <th className="p-2 text-left">Probability</th>
              <th className="p-2 text-left">Class</th>
              <th className="p-2 text-left">Created</th>
            </tr>
          </thead>
          <tbody>
            {(data?.items ?? []).map((t: any) => (
              <tr key={t.id} className="border-t border-slate-800">
                <td className="p-2">{t.id}</td>
                <td className="p-2">{t.amount.toFixed(2)}</td>
                <td className="p-2">{t.prediction_probability.toFixed(4)}</td>
                <td className="p-2">{t.predicted_class}</td>
                <td className="p-2">{t.created_at}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="flex items-center gap-2">
        <button
          className="rounded border border-slate-700 px-3 py-1 disabled:opacity-40"
          onClick={() => setPage((p) => Math.max(1, p - 1))}
          disabled={!canGoPrev}
        >
          Prev
        </button>
        <button
          className="rounded border border-slate-700 px-3 py-1 disabled:opacity-40"
          onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
          disabled={!canGoNext}
        >
          Next
        </button>
        <span className="text-sm text-slate-400">
          Page {page} of {totalPages}
        </span>
      </div>
    </div>
  );
}
