# Minimal public export, verification, and smoke-test recipes (repo-setup convention).

set shell := ["bash", "-euo", "pipefail", "-c"]
public_dir := "../recover-base-public"

# Run CPU smoke tests on the minimal public recipe (full FT + LoRA)
smoke-public:
    uv run python -m py_compile release/prepare_data.py release/recover.py
    uv run python release/recover.py --smoke --out /tmp/recover-base-smoke-ft
    uv run python release/recover.py --lora --smoke --out /tmp/recover-base-smoke-lora

# Export allowlisted public files into a clean standalone git repo (stages only, never pushes)
export-public:
    @mkdir -p "{{public_dir}}"
    @if [ ! -d "{{public_dir}}/.git" ]; then git -C "{{public_dir}}" init -b main; fi
    @find "{{public_dir}}" -mindepth 1 -maxdepth 1 ! -name .git -exec rm -rf {} +
    @while IFS=$'\t' read -r src dst; do \
        [ -z "$src" ] && continue; \
        mkdir -p "{{public_dir}}/$(dirname "$dst")"; \
        cp "$src" "{{public_dir}}/$dst"; \
    done < release/allowlist.tsv
    @git -C "{{public_dir}}" add -A
    @git -C "{{public_dir}}" diff --cached --stat

# Verify links, privacy, and layout on the exported public repo
check-public:
    @if rg -n "/home/code|/workspace|human_journal|slop/|AGENTS\.md|\.pi/|sk-|ghp_|token=" "{{public_dir}}"; then \
        echo "ERROR: private path or secret pattern found in {{public_dir}}"; exit 1; \
    fi
    @python3 -c 'import re, pathlib; root = pathlib.Path("{{public_dir}}"); \
    [exec("assert (md.parent / l.split(\"#\")[0]).resolve().exists(), f\"BROKEN: {md} -> {l}\"") \
     for md in root.rglob("*.md") for l in re.findall(r"!?\[[^\]]*\]\(([^)]+)\)", md.read_text()) \
     if not l.startswith(("http://", "https://", "#"))]; \
    print("OK: all relative links resolve")'
    @python3 ~/.agents/skills/repo-setup/scripts/check_layout.py "{{public_dir}}"

# Full local publish preparation: smoke test, export allowlist, verify privacy/links/layout, and print push steps
publish: smoke-public export-public check-public
    @echo ""
    @echo "Public repo staged and verified at {{public_dir}}."
    @echo "Inspect and push when ready:"
    @echo "  git -C {{public_dir}} diff --cached"
    @echo "  git -C {{public_dir}} commit -m 'Initial public release: OLMo 3 7B base-recovery results and minimal recipe'"
    @echo "  gh repo create wassname/recover-base-public --public --source {{public_dir}} --push"
