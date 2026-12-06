# deltanym: GGUF conversion model card

Source: <https://huggingface.co/deltanym/gpt-oss-20b-base-Q6_K-GGUF/raw/main/README.md>  
Retrieved: 2026-12-06 UTC. Scope: Source Markdown.

---

---
language:
- en
license: mit
datasets:
- HuggingFaceFW/fineweb
base_model: jxm/gpt-oss-20b-base
library_name: transformers
tags:
- llama-cpp
- gguf-my-repo
---

# deltanym/gpt-oss-20b-base-Q6_K-GGUF
This model was converted to GGUF format from [`jxm/gpt-oss-20b-base`](https://huggingface.co/jxm/gpt-oss-20b-base) using llama.cpp via the ggml.ai's [GGUF-my-repo](https://huggingface.co/spaces/ggml-org/gguf-my-repo) space.
Refer to the [original model card](https://huggingface.co/jxm/gpt-oss-20b-base) for more details on the model.

## Use with llama.cpp
Install llama.cpp through brew (works on Mac and Linux)

```bash
brew install llama.cpp

```
Invoke the llama.cpp server or the CLI.

### CLI:
```bash
llama-cli --hf-repo deltanym/gpt-oss-20b-base-Q6_K-GGUF --hf-file gpt-oss-20b-base-q6_k.gguf -p "The meaning to life and the universe is"
```

### Server:
```bash
llama-server --hf-repo deltanym/gpt-oss-20b-base-Q6_K-GGUF --hf-file gpt-oss-20b-base-q6_k.gguf -c 2048
```

Note: You can also use this checkpoint directly through the [usage steps](https://github.com/ggerganov/llama.cpp?tab=readme-ov-file#usage) listed in the Llama.cpp repo as well.

Step 1: Clone llama.cpp from GitHub.
```
git clone https://github.com/ggerganov/llama.cpp
```

Step 2: Move into the llama.cpp folder and build it with `LLAMA_CURL=1` flag along with other hardware-specific flags (for ex: LLAMA_CUDA=1 for Nvidia GPUs on Linux).
```
cd llama.cpp && LLAMA_CURL=1 make
```

Step 3: Run inference through the main binary.
```
./llama-cli --hf-repo deltanym/gpt-oss-20b-base-Q6_K-GGUF --hf-file gpt-oss-20b-base-q6_k.gguf -p "The meaning to life and the universe is"
```
or 
```
./llama-server --hf-repo deltanym/gpt-oss-20b-base-Q6_K-GGUF --hf-file gpt-oss-20b-base-q6_k.gguf -c 2048
```
