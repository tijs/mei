export interface BenchmarkResult {
  profile: string;
  household: number;
  python: number;
  meanTaskSeconds: number;
  visualPass: boolean;
  visualChangedPixels: number;
  visualBrowserErrors: number;
  visualSummary: string;
  completionTokens: number;
  maxTokens: number;
  wallSeconds: number;
}

// Text task scores come from bench320/TEXT-RESULTS.md. Visual outcomes and
// token counts come from bench320/visual-report.py and its verified receipts.
export const benchmarkResults: readonly BenchmarkResult[] = [
  {
    profile: "gemma-4-e4b-4bit",
    household: 7,
    python: 1,
    meanTaskSeconds: 44.2,
    visualPass: false,
    visualChangedPixels: 0,
    visualBrowserErrors: 0,
    visualSummary: "Disconnected shapes on a static background; no visible walking animal.",
    completionTokens: 2427,
    maxTokens: 16334,
    wallSeconds: 53.8,
  },
  {
    profile: "inkling-2-mini-mei-q4",
    household: 11,
    python: 3,
    meanTaskSeconds: 115.8,
    visualPass: true,
    visualChangedPixels: 15306,
    visualBrowserErrors: 0,
    visualSummary: "Complete spotted giraffe with a raised foreleg, visible head and feet, trees and ground shadows.",
    completionTokens: 13483,
    maxTokens: 49101,
    wallSeconds: 2159.3,
  },
  {
    profile: "groot-19b-a3b-text",
    household: 12,
    python: 3,
    meanTaskSeconds: 49.5,
    visualPass: false,
    visualChangedPixels: 0,
    visualBrowserErrors: 1,
    visualSummary: "The generated page failed at THREE.Renderer before it could draw the scene.",
    completionTokens: 13335,
    maxTokens: 67541,
    wallSeconds: 1156.7,
  },
  {
    profile: "qwen4-35b-a3b-text",
    household: 11,
    python: 3,
    meanTaskSeconds: 72.4,
    visualPass: true,
    visualChangedPixels: 14348,
    visualBrowserErrors: 0,
    visualSummary: "Complete spotted giraffe seen head-on; camera orbit also contributes to motion.",
    completionTokens: 5088,
    maxTokens: 32712,
    wallSeconds: 722.9,
  },
];
