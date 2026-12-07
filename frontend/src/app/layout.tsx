import type { Metadata } from "next";
import "./globals.css";
import Link from "next/link";

export const metadata: Metadata = {
  title: "AURA Fraud Intelligence",
  description: "Fraud detection and monitoring dashboard",
};

const nav = [
  { href: "/", label: "Overview" },
  { href: "/transactions", label: "Transactions" },
  { href: "/alerts", label: "Fraud Alerts" },
  { href: "/batch", label: "Batch Prediction" },
  { href: "/monitoring", label: "Live Monitoring" },
  { href: "/model", label: "Model Intelligence" },
  { href: "/explainability", label: "Explainability" },
  { href: "/settings", label: "Settings" },
];

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body className="min-h-screen bg-slate-950 text-slate-100">
        <div className="flex min-h-screen flex-col md:flex-row">
          <header className="border-b border-slate-800 bg-slate-900 p-3 md:hidden">
            <div className="mb-2 text-lg font-semibold text-cyan-400">AURA</div>
            <nav className="flex gap-2 overflow-x-auto pb-1 text-sm">
              {nav.map((item) => (
                <Link
                  key={item.href}
                  href={item.href}
                  className="whitespace-nowrap rounded px-2 py-1 text-slate-300 hover:bg-slate-800 hover:text-white"
                >
                  {item.label}
                </Link>
              ))}
            </nav>
          </header>
          <aside className="hidden w-64 border-r border-slate-800 bg-slate-900 p-4 md:block">
            <div className="mb-6 text-xl font-semibold text-cyan-400">AURA</div>
            <nav className="space-y-1">
              {nav.map((item) => (
                <Link
                  key={item.href}
                  href={item.href}
                  className="block rounded px-3 py-2 text-sm text-slate-300 hover:bg-slate-800 hover:text-white"
                >
                  {item.label}
                </Link>
              ))}
            </nav>
          </aside>
          <main className="min-w-0 flex-1 p-4 md:p-6">{children}</main>
        </div>
      </body>
    </html>
  );
}
