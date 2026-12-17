import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { App } from "../src/App";
import analysis from "./fixtures/analysis.demo.json";
import comparison from "./fixtures/comparison.demo.json";

const host = {
  callServerTool: vi.fn(),
  getHostContext: () => ({}),
  ontoolresult: (_response: { structuredContent: unknown }) => {},
};

vi.mock("@modelcontextprotocol/ext-apps/react", () => ({
  useHostStyles: () => {},
  useApp: ({ onAppCreated }: { onAppCreated: (app: typeof host) => void }) => {
    onAppCreated(host);
    return { app: host };
  },
}));

afterEach(cleanup);

function requestComparison() {
  fireEvent.click(screen.getByText(/compare with an added hypothesis/i));
  fireEvent.change(screen.getByLabelText(/assume additional go terms/i), { target: { value: "GO:9910003" } });
  fireEvent.click(screen.getByRole("button", { name: "Recompute" }));
}

it("keeps a late comparison out of the next host result", async () => {
  let finish!: (response: unknown) => void;
  host.callServerTool.mockReturnValueOnce(new Promise((resolve) => { finish = resolve; }));
  render(<App />);
  act(() => host.ontoolresult({ structuredContent: analysis }));
  requestComparison();
  expect(host.callServerTool).toHaveBeenCalledOnce();

  const next = { ...analysis, protein: { ...analysis.protein, accession: "X0S031" } };
  act(() => host.ontoolresult({ structuredContent: next }));
  await act(async () => { finish({ structuredContent: comparison }); });

  expect(screen.getByRole("heading", { level: 1 }).textContent).toContain("X0S031");
  expect(screen.queryByText(/same snapshot and settings/i)).toBeNull();
  expect((screen.getByLabelText(/assume additional go terms/i) as HTMLInputElement).value).toBe("");
});

it("displays the baseline returned with the comparison", async () => {
  host.callServerTool.mockResolvedValueOnce({ structuredContent: comparison });
  render(<App />);
  act(() => host.ontoolresult({ structuredContent: { ...analysis, predictions: [] } }));
  requestComparison();
  await screen.findByText(/same snapshot and settings/i);
  expect(screen.getByRole("tablist")).toBeTruthy();
});
