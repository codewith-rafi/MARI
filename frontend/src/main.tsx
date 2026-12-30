import "@fontsource-variable/atkinson-hyperlegible-next";
import "@fontsource-variable/literata";
import "@fontsource-variable/literata/wght-italic.css";
import "./styles.css";
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { setTransport } from "./api/client";
import { App } from "./App";

// The build replaces MODE with a constant, so sample code and sample data never reach a production build.
if (import.meta.env.MODE === "sample") {
  const { sampleTransport } = await import("../sample/server");
  setTransport(sampleTransport);
}

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
