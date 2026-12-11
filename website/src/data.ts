export const latestReleaseUrl = "https://github.com/tijs/mei/releases/latest";

export const modelFamilies = [
  { id: "gemma", name: "Gemma 4 E4B", modelCard: "https://gemma.ai/models/gemma-4/model-card/" },
  { id: "inkling", name: "Inkling 2 Mini", modelCard: "https://thinkingmachines.ai/model-card/inkling-2-mini/",
    logo: "model-inkling-cobalt.png", guide: "https://github.com/tijs/mei/blob/main/docs/INKLING.md" },
  { id: "groot", name: "Groot", modelCard: "https://huggingface.co/GrootTeam/Groot-19B-A3B-261023" },
  { id: "qwen4", name: "Qwen4", modelCard: "https://huggingface.co/OsaurusAI/Qwen4-35B-A3B-JANGHT3.0" },
  { id: "qwen", name: "Qwen3.6", modelCard: "https://huggingface.co/Qwen/Qwen3.6-35B-A3B" },
  { id: "ornith", name: "Ornith 1.5", modelCard: "https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B" },
] as const;

export const starterModel = {
  id: "gemma",
  family: "gemma",
  name: "Gemma 4 E4B",
  variant: "4-bit",
  tier: 16,
  fullName: "Text only in Mei",
  profile: "gemma-4-e4b-4bit",
  repo: "mlx-community/gemma-4-e4b-it-4bit",
  revision: "475b9088d29754a3379866cf5aeb6b41acd313c2",
  description: "Start here for everyday questions and short drafts on a 16 GB Mac, or when you want to leave more memory for other apps.",
} as const;

export const models = [
  starterModel,
  {
    id: "inkling-vocab-q4",
    family: "inkling",
    name: "Inkling 2 Mini vocabulary Q4",
    variant: "Vocabulary Q4",
    tier: 32,
    fullName: "26.4B parameters · text only in Mei",
    profile: "inkling-2-mini-mei-q4",
    repo: "Tostibrown/Inkling-2-Mini-Mei-Vocab-Q4",
    revision: "ab7a0a95072f7822cd47ee0eba93f7d7c1f770a7",
    description: "Start here for Inkling writing and tool calls. The embedding and output weights use 4-bit precision to save memory, and the expert weights retain their original precision.",
  },
  {
    id: "inkling-2bit",
    family: "inkling",
    name: "Inkling 2 Mini 2-bit",
    variant: "2-bit experts",
    tier: 32,
    fullName: "Text only in Mei",
    profile: "inkling-2-mini-2bit",
    repo: "VisualInference/Inkling-2-Mini-MLX-2bit",
    revision: "7c24e179b60b7fbf2834ec09b6ffbe64765b754d",
    description: "Choose this lower-memory Inkling option on a 32 GB Mac to leave more room for other apps. Its smaller weights can affect answer quality.",
  },
  {
    id: "groot",
    family: "groot",
    tier: 32,
    name: "Groot",
    variant: "4.5-bit text",
    fullName: "19B parameters",
    profile: "groot-19b-a3b-text",
    repo: "Tostibrown/Groot-19B-A3B-261023-rco-role-4.5bpw-textonly",
    revision: "53f52e0eb8d67d2941010688b2a6b8807d9a3bea",
    description:
      "For everyday questions and local assistants on a 32 GB Mac when you want to leave memory for other apps.",
  },
  {
    id: "qwen4",
    family: "qwen4",
    tier: 32,
    name: "Qwen4 35B-A3B",
    variant: "JANGHT3.0 · text only",
    fullName: "SSD-backed n-gram table",
    profile: "qwen4-35b-a3b-text",
    repo: "OsaurusAI/Qwen4-35B-A3B-JANGHT3.0",
    revision: "1a8f8703c3521f279381a54e679d8980d7b04d27",
    description:
      "Choose Qwen4 for reasoning, coding, and tool use. The SSD-backed table leaves more unified memory free. Mei warms the table at startup, and involved replies can take longer.",
  },
  {
    id: "ornith",
    family: "ornith",
    tier: 32,
    name: "Ornith 1.5",
    variant: "4-bit aligned",
    fullName: "35B parameters · text only in Mei",
    profile: "ornith-1.5-35b-a3b",
    repo: "Tostibrown/Ornith-1.5-35B-A3B-MLX-4bit-aligned",
    revision: "ddce5cd6e3d8bc720a5bac5a68c22f406f90403d",
    description:
      "Choose Ornith for longer text if you have more memory available than Groot needs.",
  },
  {
    id: "qwen-vision",
    family: "qwen",
    name: "Qwen3.6 with vision",
    variant: "Text and images",
    tier: 32,
    fullName: "35B parameters · 4-bit weights",
    profile: "qwen3.6-35b-a3b",
    repo: "mlx-community/Qwen3.6-35B-A3B-4bit",
    revision: "38740b847e4cb78f352aba30aa41c76e08e6eb46",
    description: "Choose this Qwen profile to ask about screenshots and other images.",
  },
] as const;

export function modelCommands(model: (typeof models)[number]): string {
  return `mei pull ${model.profile}\nmei setup --model ${model.profile}\nmei`;
}
