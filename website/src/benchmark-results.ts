export type BenchmarkResult = {
  profile: string;
  household: number;
  visualSummary: string;
  completionTokens: number;
  maxTokens: number;
  wallSeconds: number;
} & (
  | { python: number; meanTaskSeconds: number }
  | { python: { passed: number; attempted: number }; meanHouseholdSeconds: number; meanTaskSeconds: null }
) & (
  | { visualPass: boolean; visualChangedPixels: number; visualBrowserErrors: number }
  | { visualPass: null }
);

// See docs/BENCHMARKING.md for versions, limits and scoring.
// A null visual verdict means generation ended before the render check.
export const benchmarkResults: readonly BenchmarkResult[] = [
  {
    profile: "gemma-4-e4b-4bit",
    household: 7,
    python: 1,
    meanTaskSeconds: 45.1,
    visualPass: false,
    visualChangedPixels: 0,
    visualBrowserErrors: 0,
    visualSummary: "Disconnected shapes on a static background. No walking animal is visible.",
    completionTokens: 2427,
    maxTokens: 16334,
    wallSeconds: 53.488,
  },
  {
    profile: "majorana-1",
    household: 11,
    python: { passed: 1, attempted: 2 },
    meanTaskSeconds: null,
    meanHouseholdSeconds: 231.6,
    visualPass: null,
    visualSummary: "Generation stopped before the page was complete. Rendering and motion were untested.",
    completionTokens: 8141,
    maxTokens: 8141,
    wallSeconds: 956.689,
  },
  {
    profile: "inkling-2-mini-mei-q4",
    household: 11,
    python: 3,
    meanTaskSeconds: 118.8,
    visualPass: true,
    visualChangedPixels: 15694,
    visualBrowserErrors: 0,
    visualSummary: "Complete spotted giraffe with a raised foreleg, visible head and feet, trees and ground shadows.",
    completionTokens: 13483,
    maxTokens: 49101,
    wallSeconds: 2342.665,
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
    wallSeconds: 1246.911,
  },
  {
    profile: "qwen4-35b-a3b-text",
    household: 11,
    python: 3,
    meanTaskSeconds: 95.2,
    visualPass: true,
    visualChangedPixels: 14078,
    visualBrowserErrors: 0,
    visualSummary: "Complete spotted giraffe seen head-on. The orbiting camera also contributes to motion.",
    completionTokens: 5088,
    maxTokens: 32712,
    wallSeconds: 324.257,
  },
];
