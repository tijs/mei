export interface BenchmarkResult {
  profile: string;
  context: number;
  household: number | null;
  python: number | null;
  meanTaskSeconds: number | null;
  visual: string;
}

export const benchmarkReport = "https://github.com/tijs/local-model-bench/blob/main/results/MEI_026_COHORT.md";
export const benchmarkResults: readonly BenchmarkResult[] = [
  {
    profile: "gemma-4-e4b-4bit",
    context: 8192,
    household: 7,
    python: 1,
    meanTaskSeconds: 44.23886319987942,
    visual: "JavaScript error",
  },
  {
    profile: "inkling-2-mini-2bit",
    context: 4096,
    household: 10,
    python: 1,
    meanTaskSeconds: 263.3299300249278,
    visual: "Reply truncated",
  },
];
