export const latestReleaseUrl = "https://github.com/tijs/mei/releases/latest";

export const modelFamilies = [
  { id: "gemma", name: "Gemma 4 E4B", modelCard: "https://gemma.ai/models/gemma-4/model-card/" },
  { id: "inkling", name: "Inkling 2 Mini", modelCard: "https://thinkingmachines.ai/model-card/inkling-2-mini/",
    logo: "model-inkling-cobalt.png", guide: "https://github.com/tijs/mei/blob/main/docs/INKLING.md" },
  { id: "groot", name: "Groot", modelCard: "https://huggingface.co/GrootTeam/Groot-19B-A3B-261023" },
  { id: "qwen4", name: "Qwen4", logo: "model-qwen.png",
    modelCard: "https://huggingface.co/OsaurusAI/Qwen4-35B-A3B-JANGHT3.0" },
] as const;

export const starterModel = {
  id: "gemma",
  family: "gemma",
  name: "Gemma 4 E4B",
  variant: "4-bit",
  tier: 16,
  fullName: "4-bit · text only in Mei",
  profile: "gemma-4-e4b-4bit",
  repo: "mlx-community/gemma-4-e4b-it-4bit",
  revision: "475b9088d29754a3379866cf5aeb6b41acd313c2",
  description: "Start here for everyday questions and short drafts on a 16 GB Mac, or when you want to leave more memory for other apps.",
} as const;

export const models = [
  starterModel,
  {
    id: "majorana",
    family: "inkling",
    name: "Majorana 1",
    variant: "Majorana 1",
    tier: 16,
    fullName: "Compressed Inkling 2 Mini · text chat",
    profile: "majorana-1",
    repo: "SyzygyResearch/Majorana-1-GGUF",
    revision: "7da69d7a02d071572d62d180af196205fa15861b",
    description: "Try Majorana for step-by-step reasoning and code questions. It takes more time and memory than Gemma and uses a separate Metal runtime included with Mei.",
  },
  {
    id: "inkling-vocab-q4",
    family: "inkling",
    name: "Inkling 2 Mini Mei vocabulary Q4",
    variant: "Vocabulary Q4",
    tier: 32,
    fullName: "26.4B parameters · text only in Mei",
    profile: "inkling-2-mini-mei-q4",
    repo: "Tostibrown/Inkling-2-Mini-Mei-Vocab-Q4",
    revision: "ab7a0a95072f7822cd47ee0eba93f7d7c1f770a7",
    description: "Start here for Inkling writing and tool calls. The embedding and output weights use 4-bit precision to save memory, and the expert weights retain their original precision.",
  },
  {
    id: "groot",
    family: "groot",
    tier: 32,
    name: "Groot",
    variant: "4.5-bit text",
    fullName: "19B parameters · text only in Mei",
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
    fullName: "35B-A3B · text only in Mei",
    profile: "qwen4-35b-a3b-text",
    repo: "OsaurusAI/Qwen4-35B-A3B-JANGHT3.0",
    revision: "1a8f8703c3521f279381a54e679d8980d7b04d27",
    description:
      "Choose Qwen4 for reasoning, coding, and tool use. The SSD-backed table leaves more unified memory free. Mei warms the table at startup. In longer chats, it can reuse saved conversation state to shorten the wait between turns.",
  },
] as const;

export function modelCommands(model: (typeof models)[number]): string {
  return `mei pull ${model.profile}\nmei setup --model ${model.profile}\nmei`;
}
