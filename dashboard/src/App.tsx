import { Navigate, Route, Routes } from "react-router-dom";
import Layout from "./components/Layout";
import { useAuth } from "./lib/auth";
import { LiveProvider } from "./lib/live";
import AlertsPage from "./pages/AlertsPage";
import DevicesPage from "./pages/DevicesPage";
import LivePage from "./pages/LivePage";
import LoginPage from "./pages/LoginPage";
import MapPage from "./pages/MapPage";
import PersonsPage from "./pages/PersonsPage";
import RecordingsPage from "./pages/RecordingsPage";
import RulesPage from "./pages/RulesPage";
import TrainingPage from "./pages/TrainingPage";
import UsersPage from "./pages/UsersPage";

export default function App() {
  const { user } = useAuth();
  if (!user) {
    return (
      <Routes>
        <Route path="*" element={<LoginPage />} />
      </Routes>
    );
  }
  return (
    <LiveProvider>
      <Layout>
        <Routes>
          <Route path="/" element={<LivePage />} />
          <Route path="/map" element={<MapPage />} />
          <Route path="/alerts" element={<AlertsPage />} />
          <Route path="/recordings" element={<RecordingsPage />} />
          <Route path="/persons" element={<PersonsPage />} />
          <Route path="/rules" element={<RulesPage />} />
          <Route path="/training" element={<TrainingPage />} />
          <Route path="/devices" element={<DevicesPage />} />
          {user.role === "admin" && <Route path="/users" element={<UsersPage />} />}
          <Route path="*" element={<Navigate to="/" />} />
        </Routes>
      </Layout>
    </LiveProvider>
  );
}
