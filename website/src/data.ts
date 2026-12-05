const releaseVersion = "0.26.0";
export const release = {
  version: releaseVersion,
  url: `https://github.com/tijs/mei/releases/tag/v${releaseVersion}`,
  archive: `https://github.com/tijs/mei/releases/download/v${releaseVersion}/mei-${releaseVersion}-macos-arm64.tar.gz`,
};

export const modelFamilies = [
  { id: "gemma", name: "Gemma 4 E4B", modelCard: "https://gemma.ai/models/gemma-4/model-card/" },
  { id: "inkling", name: "Inkling 2 Mini", modelCard: "https://thinkingmachines.ai/model-card/inkling-2-mini/",
    logo: "model-inkling-cobalt.png", guide: `https://github.com/tijs/mei/blob/v${releaseVersion}/docs/INKLING.md` },
  { id: "groot", name: "Groot", modelCard: "https://huggingface.co/GrootTeam/Groot-19B-A3B-261023" },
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
  automaticSettings: "Start with a 4,096-token window for everyday chat, or choose coding or documents for 8,192 tokens.",
  repo: "mlx-community/gemma-4-e4b-it-4bit",
  revision: "475b9088d29754a3379866cf5aeb6b41acd313c2",
  description: "For everyday questions and short drafts when you want to leave more memory for other apps. Its setup window is smaller than Groot’s.",
  preparation: "The download is 4.82 GiB. Mei peaked at 5.11 GiB of process memory with an 8,192-token window on a 32 GiB M1 Max. Short replies started in 0.17–0.26 seconds and the tested 120-token reply ran at about 49 tokens per second.",
} as const;

export const models = [
  starterModel,
  {
    id: "inkling-2bit",
    family: "inkling",
    name: "Inkling 2 Mini 2-bit",
    variant: "2-bit experts",
    tier: 16,
    fullName: "Text only in Mei",
    profile: "inkling-2-mini-2bit",
    automaticSettings: "Setup offers up to 4,096 tokens for input and reply combined.",
    repo: "VisualInference/Inkling-2-Mini-MLX-2bit",
    revision: "7c24e179b60b7fbf2834ec09b6ffbe64765b754d",
    description: "For running Inkling on a Mac with less memory. Its smaller weights can trade some answer quality for room to run.",
    preparation: "The download is 9.09 GiB without the draft model. Mei peaked at 10.37 GiB of process memory on a 32 GiB M1 Max. Short replies started in 0.69–0.80 seconds, while a test near the window’s limit took about a minute to start replying.",
  },
  {
    id: "groot",
    family: "groot",
    tier: 32,
    name: "Groot",
    variant: "4.5-bit text",
    fullName: "19B parameters",
    profile: "groot-19b-a3b-text",
    automaticSettings:
      "Mei automatically loads Groot’s measured settings: 256-token prefill, conversation anchors off, stock decode kernels and eligible blocked prefill. No kernel flags are needed.",
    repo: "Tostibrown/Groot-19B-A3B-261023-rco-role-4.5bpw-textonly",
    revision: "53f52e0eb8d67d2941010688b2a6b8807d9a3bea",
    description:
      "Start here for everyday questions and local assistants. Groot left more memory free than the larger models in the M1 Max tests.",
    preparation:
      "Uses hermitdave’s MLX version. We removed image-processing weights and unused multi-token prediction components, and corrected the settings describing weight precision. The retained language-model weights are unchanged.",
  },
  {
    id: "qwen",
    family: "qwen",
    tier: 32,
    name: "Qwen3.6",
    variant: "Text only",
    fullName: "35B parameters · 4-bit weights",
    profile: "qwen3.6-35b-a3b-text",
    automaticSettings:
      "Mei automatically loads Qwen’s measured settings: 1024-token prefill on a fitting Mac and two conversation anchors. Smaller devices use the documented prefill fallback.",
    repo: "Tostibrown/Qwen3.6-35B-A3B-4bit-textonly",
    revision: "693d7a0f4d0c1feb97d8e885ceb2c67d3eb98a56",
    description:
      "Use this Qwen profile for coding and tools. Repeated conversations can start replying sooner by reusing prompt state.",
    preparation:
      "Uses mlx-community’s 4-bit MLX version with the image-processing weights removed. The text weights, tokenizer and chat template are unchanged. This version accepts text only.",
  },
  {
    id: "ornith",
    family: "ornith",
    tier: 32,
    name: "Ornith 1.5",
    variant: "4-bit aligned",
    fullName: "35B parameters · text only in Mei",
    profile: "ornith-1.5-35b-a3b",
    automaticSettings:
      "Mei automatically loads Ornith’s measured settings: 1024-token prefill on a fitting Mac and conversation anchors off. Smaller devices use the documented prefill fallback.",
    repo: "Tostibrown/Ornith-1.5-35B-A3B-MLX-4bit-aligned",
    revision: "ddce5cd6e3d8bc720a5bac5a68c22f406f90403d",
    description:
      "Choose Ornith for longer text. It uses more memory than Groot at the tested settings.",
    preparation:
      "Uses Ornith’s 4-bit MLX version. We changed the file padding to align the stored weights. The weight values are unchanged.",
  },
  {
    id: "qwen-vision",
    family: "qwen",
    name: "Qwen3.6 with vision",
    variant: "Text and images",
    tier: 32,
    fullName: "35B parameters · 4-bit weights",
    profile: "qwen3.6-35b-a3b",
    automaticSettings: "Send image attachments, such as a screenshot, alongside your question.",
    repo: "mlx-community/Qwen3.6-35B-A3B-4bit",
    revision: "38740b847e4cb78f352aba30aa41c76e08e6eb46",
    description: "Choose this Qwen profile to ask about a screenshot. The text-only Qwen profile has stronger measured tool reliability.",
    preparation: "Uses the pinned MLX Community 4-bit checkpoint with image weights. Mei accepts up to 24 megapixels across the images in a request.",
  },
  {
    id: "inkling",
    family: "inkling",
    tier: 32,
    name: "Inkling 2 Mini",
    variant: "Original weights",
    fullName: "26.4B parameters · text-only in Mei · NVFP4/MXFP8",
    profile: "inkling-2-mini",
    automaticSettings:
      "Mei applies automatic context sizing for the prompt and reply, 4,096-token default output cap, 128-token prefill and one active generation. This profile supports text chat, streaming and tool calls. Prefix reuse, image input, speculative decoding and constrained output are outside its scope.",
    repo: "nativ-community/Inkling-2-Mini-nvfp4",
    revision: "26f71eef259a1dd7fc476778d67020351e0dfb8c",
    description:
      "Pick the original Inkling weights for comparison with the vocabulary Q4 version. Original Inkling uses more memory and replies slower in the paired tests.",
    preparation:
      "Uses nativ-community’s MLX bundle. Mei fetches the pinned revision and skips unused speculative decoding weights.",
  },
  {
    id: "inkling-vocab-q4",
    family: "inkling",
    name: "Inkling 2 Mini vocabulary Q4",
    variant: "Vocabulary Q4",
    tier: 32,
    fullName: "Text only in Mei",
    profile: "inkling-2-mini-mei-q4",
    automaticSettings: "Mei chooses its context window on startup. See the Inkling guide for the optional in-memory prefix cache.",
    repo: "Tostibrown/Inkling-2-Mini-Mei-Vocab-Q4",
    revision: "ab7a0a95072f7822cd47ee0eba93f7d7c1f770a7",
    description: "For writing or tool calls. The smaller vocabulary tables save memory and reply faster than original Inkling in paired tests.",
    preparation: "Mei’s repack compresses the embedding and output projection. Original Inkling passed 22 of 25 tasks in the paired suite and vocabulary Q4 passed 20.",
  },
] as const;

export function modelCommands(model: (typeof models)[number]): string {
  return `mei pull ${model.profile}\nmei setup --model ${model.profile}\nmei`;
}
