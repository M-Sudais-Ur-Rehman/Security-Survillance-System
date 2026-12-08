import { lazy, Suspense } from "react";
import { Navigate, Route, Routes, useLocation } from "react-router-dom";
import ErrorBoundary from "./components/ErrorBoundary";
import AppShell from "./components/layout/AppShell";
import { isAdmin, useAuth } from "./lib/auth";
import { LiveProvider } from "./lib/live";
import LoginPage from "./pages/LoginPage";
import OverviewPage from "./pages/OverviewPage";

// Heavier pages are code-split so the first paint after login stays fast.
const LiveWallPage = lazy(() => import("./pages/LiveWallPage"));
const MapPage = lazy(() => import("./pages/MapPage"));
const SensorsPage = lazy(() => import("./pages/SensorsPage"));
const AlertsPage = lazy(() => import("./pages/AlertsPage"));
const RecordingsPage = lazy(() => import("./pages/RecordingsPage"));
const PeoplePage = lazy(() => import("./pages/PeoplePage"));
const IdentitiesPage = lazy(() => import("./pages/IdentitiesPage"));
const RulesPage = lazy(() => import("./pages/RulesPage"));
const DevicesPage = lazy(() => import("./pages/DevicesPage"));
const TrainingPage = lazy(() => import("./pages/TrainingPage"));
const UsersPage = lazy(() => import("./pages/UsersPage"));
const SettingsPage = lazy(() => import("./pages/SettingsPage"));
const ReportsPage = lazy(() => import("./pages/ReportsPage"));
const AuditPage = lazy(() => import("./pages/AuditPage"));
const HealthPage = lazy(() => import("./pages/HealthPage"));
const SetupPage = lazy(() => import("./pages/SetupPage"));
const IncidentReportPage = lazy(() => import("./pages/IncidentReportPage"));

const Loading = () => (
  <div className="grid h-full place-items-center"><div className="h-8 w-8 animate-spin rounded-full border-2 border-brand/30 border-t-brand" /></div>
);

export default function App() {
  const { user } = useAuth();
  const loc = useLocation();
  if (user && loc.pathname.startsWith("/incident/")) {
    // Stand-alone printable page (no shell, no live socket).
    return <ErrorBoundary><Suspense fallback={<Loading />}><Routes><Route path="/incident/:id" element={<IncidentReportPage />} /></Routes></Suspense></ErrorBoundary>;
  }
  if (!user) {
    return (
      <Routes>
        <Route path="*" element={<LoginPage />} />
      </Routes>
    );
  }
  return (
    <LiveProvider>
      <AppShell>
        <ErrorBoundary key={loc.pathname}>
        <Suspense fallback={<Loading />}>
          <Routes>
            <Route path="/" element={<OverviewPage />} />
            <Route path="/live" element={<LiveWallPage />} />
            <Route path="/map" element={<MapPage />} />
            <Route path="/sensors" element={<SensorsPage />} />
            <Route path="/alerts" element={<AlertsPage />} />
            <Route path="/recordings" element={<RecordingsPage />} />
            <Route path="/people" element={<PeoplePage />} />
            <Route path="/identities" element={<IdentitiesPage />} />
            <Route path="/persons" element={<Navigate to="/people" replace />} />
            <Route path="/rules" element={<RulesPage />} />
            <Route path="/devices" element={<DevicesPage />} />
            <Route path="/training" element={<TrainingPage />} />
            {isAdmin(user) && <Route path="/users" element={<UsersPage />} />}
            <Route path="/settings" element={<SettingsPage />} />
            <Route path="/reports" element={<ReportsPage />} />
            <Route path="/health" element={<HealthPage />} />
            {isAdmin(user) && <Route path="/setup" element={<SetupPage />} />}
            {isAdmin(user) && <Route path="/audit" element={<AuditPage />} />}
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </Suspense>
        </ErrorBoundary>
      </AppShell>
    </LiveProvider>
  );
}
