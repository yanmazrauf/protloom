// TEST-ONLY MCP Apps host built on the official AppBridge. Feeds demo fixtures to the
// built view and records the view's tool calls and download requests.
import { AppBridge, PostMessageTransport } from "@modelcontextprotocol/ext-apps/app-bridge";
import analysis from "../fixtures/analysis.demo.json";
import comparison from "../fixtures/comparison.demo.json";

declare global {
  interface Window {
    __APP_HTML: string;
    __calls: unknown[];
    __downloads: unknown[];
    __bridge: AppBridge;
  }
}

window.__calls = [];
window.__downloads = [];
const theme = new URLSearchParams(location.search).get("theme") === "dark" ? "dark" : "light";
const iframe = document.getElementById("app") as HTMLIFrameElement;
const bridge = new AppBridge(null, { name: "TestHost", version: "0" }, { serverTools: {}, downloadFile: {} },
  { hostContext: { theme } });
window.__bridge = bridge;
bridge.oncalltool = async (params) => {
  window.__calls.push(params);
  return { content: [{ type: "text", text: "comparison" }], structuredContent: params.name === 'predict_functions' ? analysis : comparison };
};
bridge.ondownloadfile = async (params) => {
  window.__downloads.push(params);
  return {};
};
bridge.oninitialized = () => {
  bridge.sendToolInput({ arguments: { accession: "X0S030", limit: 8 } });
  bridge.sendToolResult({ content: [{ type: "text", text: "analysis" }], structuredContent: analysis });
};
iframe.addEventListener("load", () => {
  bridge.connect(new PostMessageTransport(iframe.contentWindow!, iframe.contentWindow!));
}, { once: true });
iframe.srcdoc = window.__APP_HTML;
