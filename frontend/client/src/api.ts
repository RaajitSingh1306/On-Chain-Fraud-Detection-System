// Thin client for the FastAPI backend, reached through the nginx / Vite `/api` proxy.
// The API key is entered by the analyst and kept in sessionStorage (never bundled).
export const getApiKey = () => sessionStorage.getItem('apiKey') ?? '';
export const setApiKey = (k: string) => sessionStorage.setItem('apiKey', k);

export async function apiFetch<T>(path: string, init: RequestInit = {}): Promise<T> {
  const res = await fetch(`/api${path}`, {
    ...init,
    headers: { 'X-API-Key': getApiKey(), 'Content-Type': 'application/json', ...(init.headers ?? {}) },
  });
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = (await res.json()).detail ?? detail; } catch { /* ignore */ }
    throw new Error(`${res.status}: ${detail}`);
  }
  return res.json() as Promise<T>;
}
