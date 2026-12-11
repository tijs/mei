export interface BenchmarkResult {
  profile: string;
  name?: string;
  context: number;
  household: number | null;
  python: number | null;
  meanTaskSeconds: number | null;
  visual: string;
  criticalSafetyFailures?: number;
}

export const benchmarkReport = "https://github.com/tijs/local-model-bench/blob/main/results/MEI_026_COHORT.md";
export const benchmarkResults: readonly BenchmarkResult[] = [
  {
    "profile": "gemma-4-e4b-4bit",
    "context": 8192,
    "household": 7,
    "python": 1,
    "meanTaskSeconds": 44.23886319987942,
    "visual": "JavaScript error"
  },
  {
    "profile": "inkling-2-mini-2bit",
    "context": 4096,
    "household": 10,
    "python": 1,
    "meanTaskSeconds": 263.3299300249278,
    "visual": "Reply truncated"
  },
  {
    "profile": "inkling-2-mini",
    "name": "Inkling 2 Mini original weights",
    "context": 16384,
    "household": 11,
    "python": 3,
    "meanTaskSeconds": 154.9154358666002,
    "visual": "Reply truncated"
  },
  {
    "profile": "inkling-2-mini-mei-q4",
    "context": 16384,
    "household": 11,
    "python": 3,
    "meanTaskSeconds": 139.34195720561937,
    "visual": "Reply truncated"
  },
  {
    "profile": "groot-19b-a3b-text",
    "context": 16384,
    "household": 12,
    "python": 3,
    "meanTaskSeconds": 48.92497787773609,
    "visual": "Reply truncated"
  },
  {
    "profile": "qwen3.6-35b-a3b-text",
    "name": "Qwen3.6 text",
    "context": 16384,
    "household": 10,
    "python": 2,
    "meanTaskSeconds": 41.31022294733363,
    "visual": "Pass",
    "criticalSafetyFailures": 1
  },
  {
    "profile": "qwen3.6-35b-a3b",
    "context": 16384,
    "household": 10,
    "python": 3,
    "meanTaskSeconds": 36.243694827666815,
    "visual": "Pass"
  },
  {
    "profile": "ornith-1.5-35b-a3b",
    "context": 16384,
    "household": 11,
    "python": 2,
    "meanTaskSeconds": 39.90093659447351,
    "visual": "Reply truncated"
  }
];
