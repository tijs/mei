# Mei 1.0.2

Gemma 4 E4B now leaves room for a final answer automatically when a plain chat request asks for thinking. There is no server-wide thinking budget to choose. You can remove `--gemma-thinking-limit` from existing launch scripts. Mei accepts the old argument with a warning and ignores its value.

If Gemma has already answered or finished thinking, Mei leaves the reply alone. For a reply budget of at least 256 tokens, Mei sets aside one eighth of that budget, up to 64 tokens including the channel markers. If the opening thought is still running at that point, Mei closes it. This can change the answer and does not guarantee correctness. The rule does not turn thinking on. It skips short budgets, tools, structured output, raw completions and prefix cache reuse.

We compared Mei 1.0.1 and 1.0.2 on a 32 GiB M1 Max with the same 4-bit Gemma weights. Each server handled mixed requests without restarting between budgets. On the [first set of 64 requests](https://github.com/tijs/mei/blob/v1.0.2/docs/gemma-answer-budget.json) we used to refine the rule, strict matches rose from 32 to 37. On 36 fresh requests they rose from 18 to 22. No previously correct answer was lost on either set. All 16 ordinary replies matched exactly. Empty replies fell from 26 to 12. All 12 remaining blanks had a 128-token cap.

## Installation

The archive, signed installer and Homebrew package now include the Swift Span compatibility library. Earlier packages could fail before startup if the Mac lacked both the system library and a matching developer toolchain.

If you install manually, keep `libswiftCompatibilitySpan.dylib` and `mlx.metallib` alongside `mei` in the extracted `bin` directory. No model downloads or settings changes are needed.

We verified local loading on macOS 27.2.1 using an isolated copy forced to use the bundled library. We have not run this build on macOS 15.
