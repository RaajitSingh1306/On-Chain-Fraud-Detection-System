import { Outlet } from 'react-router-dom';
import NavBar from './NavBar';
import DisclaimerBanner from '../shared/DisclaimerBanner';

export default function PageShell() {
  return (
    <div className="min-h-screen bg-background text-foreground flex flex-col relative">
      <NavBar />
      <div className="w-full bg-amber-500/10 text-amber-300 text-xs text-center py-1">Wallet Lookup and System Health query the live FastAPI backend; Overview, Clusters, Path, and other admin views are static demos.</div>
      <main className="flex-1 w-full max-w-[1440px] mx-auto px-4 md:px-12 pt-8 pb-24">
        <Outlet />
      </main>
      <DisclaimerBanner />
    </div>
  );
}
