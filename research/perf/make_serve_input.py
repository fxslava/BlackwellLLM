"""Write a blackwell_llm --serve stdin script to a file, so the engine can be run
under nsys/ncu with no Python in the profiled process tree.

    python make_serve_input.py <out_file> <approx_prompt_tokens> <max_new>

The prompt is repeated English prose; token count is approximate (~1.3 tokens
per word for this tokenizer) and the engine reports the exact prompt_tokens it
saw in its <<<RESULT ...>>> line, which is the number to quote.
"""
import sys

out, approx_tokens, max_new = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])

SENTENCE = ("The quick brown fox jumps over the lazy dog while the engine "
            "measures how long each projection takes to complete. ")
words_needed = max(1, int(approx_tokens / 1.35))
prompt = (SENTENCE * (words_needed // len(SENTENCE.split()) + 2))
prompt = " ".join(prompt.split()[:words_needed])

blob = prompt.encode("utf-8")
# GEN <byte_len> <max_new> <max_input_tokens> <temp> <top_p> <chat>
header = f"GEN {len(blob)} {max_new} 32768 0.000 1.000 0\n".encode("utf-8")
with open(out, "wb") as f:
    f.write(header + blob + b"\n")
print(f"{out}: {len(blob)} prompt bytes, {words_needed} words, max_new={max_new}")
