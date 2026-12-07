export default function SettingsPage() {
  return (
    <div className="space-y-4">
      <h1 className="text-2xl font-semibold">Settings</h1>
      <div className="rounded border border-slate-800 bg-slate-900 p-4 text-sm text-slate-300">
        <p>API base URL is configured via NEXT_PUBLIC_API_BASE_URL.</p>
        <p>Model and threshold are loaded from the frozen Phase 6 bundle on the backend.</p>
      </div>
    </div>
  );
}
