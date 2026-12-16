import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import App from "./App";
import Explorer from "./explorer/Explorer";
import Home from "./home/Home";
import { useRoute } from "./route";
import "./styles.css";

function Root() {
  const route = useRoute();
  if (route.view === "story") return <App />;
  if (route.view === "run") return <Explorer />;
  return <Home />;
}

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <Root />
  </StrictMode>,
);
