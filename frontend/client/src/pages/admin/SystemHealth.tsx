import { MetricCard } from '@/components/shared/MetricCard';
import { useEffect, useState } from 'react';
import { apiFetch } from '@/api';

type Health = { status: string; neo4j?: string; redis?: string; node_count?: number | null };

export default function SystemHealth() {
  const [api, setApi] = useState<string>('CHECKING');
  const [detail, setDetail] = useState<Health | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [checkedAt, setCheckedAt] = useState<string>('-');

  const refresh = async () => {
    try {
      const h = await apiFetch<Health>('/health');
      setApi(h.status === 'ok' ? 'HEALTHY' : 'DEGRADED');
    } catch {
      setApi('DOWN');
    }
    try {
      setDetail(await apiFetch<Health>('/health/detailed'));
      setError(null);
    } catch (e: any) {
      setDetail(null);
      setError(String(e.message ?? e));
    }
    setCheckedAt(new Date().toLocaleTimeString());
  };

  useEffect(() => {
    refresh();
    const t = setInterval(refresh, 15000);
    return () => clearInterval(t);
  }, []);

  const st = (s?: string) => (s === 'healthy' || s === 'HEALTHY' ? 'success' : 'danger');
  return (
    <div className="flex flex-col gap-6 animate-in fade-in duration-slow">
      <div className="flex items-center justify-between">
        <h1 className="text-2xl font-bold">System Health</h1>
        <div className="text-sm text-[var(--color-text-secondary)]">Live probe · last checked {checkedAt}</div>
      </div>
      {error && <div className="text-sm text-[var(--color-text-danger)]">Detailed probe unavailable: {error} (enter an API key on the Wallet page)</div>}
      <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
        <MetricCard label="FastAPI" value={api} status={st(api)} subtext="GET /health" />
        <MetricCard label="Neo4j" value={(detail?.neo4j ?? 'unknown').toUpperCase()} status={st(detail?.neo4j)}
          subtext={detail?.node_count != null ? `Nodes: ${detail.node_count.toLocaleString()}` : 'GET /health/detailed'} />
        <MetricCard label="Redis" value={(detail?.redis ?? 'unknown').toUpperCase()} status={st(detail?.redis)} subtext="GET /health/detailed" />
      </div>
      <div className="text-xs text-[var(--color-text-muted)]">
        Latency charts and cache controls were removed: no metrics endpoint exists, so they would only be mock data.
      </div>
    </div>
  );
}
