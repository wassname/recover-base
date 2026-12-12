# Smoke-test, plotting, and repository checks.

set shell := ["bash", "-euo", "pipefail", "-c"]

# Compile all kept scripts and run CPU smoke tests for training + behavior judge
smoke:
    rm -rf outputs/olmo/smoke
    uv run python -m py_compile modal/app.py scripts/*.py scripts/data/*.py scripts/eval/*.py scripts/plot/*.py
    HF_HUB_OFFLINE=1 uv run python scripts/main.py --smoke --schedule wsd --ema-decay 0.95 --reg coupled_l2 --reg-ratio 0.15 --gate-shrink 0.0 --peak-lr 1.5e-5 --min-lr 0.0 --chat-every 10
    uv run python scripts/eval/behavior_jev.py --dry-run

# Regenerate the hero scaling figure and social preview PNG
plot:
    uv run python scripts/plot/scaling.py

# Verify all relative Markdown links in active docs resolve and check directory layout
check:
    @python3 -c 'import re, pathlib; root = pathlib.Path("."); \
    mds = [root / "README.md", root / "docs/demos.md", root / "docs/sources/README.md"]; \
    bad = [(str(md), l) for md in mds for l in re.findall(r"!?\[[^\]]*\]\(([^)]+)\)", md.read_text()) \
           if not l.startswith(("http://", "https://", "#")) and not (md.parent / l.split("#")[0]).resolve().exists()]; \
    assert not bad, f"BROKEN LINKS: {bad}"; \
    print("OK: all relative links in README, demos, and sources resolve")'
    @python3 ~/.agents/skills/repo-setup/scripts/check_layout.py .
