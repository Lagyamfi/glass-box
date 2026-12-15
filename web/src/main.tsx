import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import App from "./App";
import Explorer from "./explorer/Explorer";
import "./styles.css";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    {new URLSearchParams(location.search).get("view") === "explore" ? <Explorer /> : <App />}
  </StrictMode>,
);
