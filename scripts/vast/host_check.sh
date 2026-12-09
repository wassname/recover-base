#!/usr/bin/env bash
# Is this rented box worth keeping? Run right after the first SSH, before any setup:
#   ssh -p PORT root@HOST 'bash -s' < host_check.sh
# Prints one line per check and a final HOST_CHECK PASS|FAIL line; exits 1 on FAIL. On FAIL destroy the box and exclude the machine.
# Sanity floors, not tuning (env): MIN_DOWN_MBS=30 (one stream; 28 GB in ~16 min; a 15 MB/s box then failed setup) MIN_DISK_MBS=300 MIN_CUDA=12.0 MIN_FREE_GB=200 MIN_TFLOPS (default 40% of the card's BF16 spec, else 60) MIN_RAM_GB=32 MIN_READ_MBS=500 MIN_H2D_GBS=8 TEST_DIR=/workspace
# -- PI/Claude, 2026-11-16
set -u
MIN_DOWN_MBS=${MIN_DOWN_MBS:-30}; MIN_RAM_GB=${MIN_RAM_GB:-32}; MIN_READ_MBS=${MIN_READ_MBS:-500}; MIN_H2D_GBS=${MIN_H2D_GBS:-8}; [ -n "${MIN_TFLOPS:-}" ] && MIN_TFLOPS_SET=1; MIN_TFLOPS=${MIN_TFLOPS:-60}; MIN_DISK_MBS=${MIN_DISK_MBS:-300}; MIN_CUDA=${MIN_CUDA:-12.0}; MIN_FREE_GB=${MIN_FREE_GB:-200}
TEST_DIR=${TEST_DIR:-/workspace}; [ -d "$TEST_DIR" ] || TEST_DIR=$PWD
# ~1 GB of a public Hugging Face file: the same CDN the model weights come from
URL=${SPEED_URL:-https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/resolve/main/model.safetensors}
fail=0
check() {  # name, value, min, unit
  if awk -v v="$2" -v m="$3" 'BEGIN{exit !(v+0 >= m+0)}'; then echo "ok    $1 = $2 $4 (min $3)"; else echo "FAIL  $1 = $2 $4 (min $3)"; fail=1; fi
}

gpu=$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>&1 | head -1) || gpu=""
# newer drivers (615.x) print the CUDA version in a different header; fall back to nvidia-smi -q -- PI/Claude 2026-11-22
cuda=$( (nvidia-smi 2>/dev/null; nvidia-smi -q 2>/dev/null) | grep -oE 'CUDA[A-Za-z ]*Version *: *[0-9]+\.[0-9]+' | head -1 | grep -oE '[0-9]+\.[0-9]+$')
if [ -z "$cuda" ]; then echo "FAIL  nvidia-smi: $gpu"; fail=1; else echo "ok    gpu = $gpu"; check "driver's max CUDA" "$cuda" "$MIN_CUDA" ""; fi

free_gb=$(df -BG --output=avail "$TEST_DIR" | tail -1 | tr -dc 0-9)
check "free disk on $TEST_DIR" "$free_gb" "$MIN_FREE_GB" GB

f="$TEST_DIR/.host_check_$$"
disk=$(dd if=/dev/zero of="$f" bs=1M count=2048 oflag=direct 2>&1 | awk '/copied/ {v=$(NF-1); u=$NF; if (u=="GB/s") v*=1000; if (u=="kB/s") v/=1000; print v}')
check "disk write (2 GB, direct)" "${disk:-0}" "$MIN_DISK_MBS" MB/s
rd=$(dd if="$f" of=/dev/null bs=1M iflag=direct 2>&1 | awk '/copied/ {v=$(NF-1); u=$NF; if (u=="GB/s") v*=1000; if (u=="kB/s") v/=1000; print v}')
rm -f "$f"
check "disk read (2 GB, direct): model loads" "${rd:-0}" "$MIN_READ_MBS" MB/s
ram=$(awk '/MemAvailable/ {printf "%d", $2/1048576}' /proc/meminfo)
check "available RAM" "${ram:-0}" "$MIN_RAM_GB" GB

bps=$(curl -sfL --max-time 40 -r 0-1073741823 -o /dev/null -w '%{speed_download}' "$URL" 2>/dev/null); rc=$?
[ $rc = 0 ] || [ $rc = 28 ] || echo "note  curl exit $rc on $URL (22 = HTTP error: the test file moved, set SPEED_URL)"  # 28 = hit the 40 s cap
check "download (up to 1 GB or 40 s, Hugging Face)" "$(awk -v b="${bps:-0}" 'BEGIN{printf "%.0f", b/1e6}')" "$MIN_DOWN_MBS" MB/s

# GPU speed: a box can pass every check above and still train 12x slower (recover-base, 2026-12-08: A100 PCIe at
# 100% util, 107 W, 156 tokens/s vs 1,970 on another A100). bf16 8192^2 matmul; A100 ~250, RTX PRO 6000 / H100 higher.
PY=$(command -v python3 || command -v python)
tf=$($PY - 2>/dev/null <<'EOF'
import time, torch
a = torch.randn(8192, 8192, device='cuda', dtype=torch.bfloat16); b = torch.randn_like(a)
for _ in range(3): a @ b
torch.cuda.synchronize(); t = time.time(); n = 20
for _ in range(n): a @ b
torch.cuda.synchronize(); print(f"{2 * 8192**3 * n / (time.time() - t) / 1e12:.0f}")
EOF
)
# Floor = 25% of the card's dense BF16 spec (NVIDIA datasheets), unless MIN_TFLOPS is set. Measured 8192^2 bf16 matmul on a
# healthy A100 80GB PCIe: ~238 TFLOPS (Quarel 2024), 258 sustained (stas00 ml-engineering); H100 SXM ~790 (Jarvislabs).
spec=0
case "$gpu" in
  *"RTX PRO 6000"*Max-Q*) spec=439 ;; *"RTX PRO 6000"*) spec=504 ;; *H200*|*"H100 SXM"*|*H100*HBM3*) spec=989 ;;
  *H100*) spec=756 ;; *A100*) spec=312 ;; *"RTX 6000 Ada"*) spec=364 ;; *L40S*) spec=362 ;; *4090*) spec=165 ;; *3090*) spec=71 ;;
esac
[ -z "${MIN_TFLOPS_SET:-}" ] && [ "$spec" -gt 0 ] && MIN_TFLOPS=$(( spec * 25 / 100 ))
# Host-to-GPU copy speed: a PCIe link trained down (e.g. x1 or Gen1) still passes nvidia-smi. Gen4 x16 ~25 GB/s pinned.
h2d=$($PY - 2>/dev/null <<'EOF'
import time, torch
x = torch.empty(1 << 30, dtype=torch.uint8).pin_memory(); y = torch.empty_like(x, device='cuda')
y.copy_(x); torch.cuda.synchronize(); t = time.time()
for _ in range(5): y.copy_(x, non_blocking=True)
torch.cuda.synchronize(); print(f"{5 * x.numel() / (time.time() - t) / 1e9:.1f}")
EOF
)
[ -n "$h2d" ] && check "host-to-GPU copy (pinned, 1 GB)" "$h2d" "$MIN_H2D_GBS" GB/s
if [ -n "$tf" ]; then check "bf16 matmul" "$tf" "$MIN_TFLOPS" TFLOPS; else echo "note  bf16 matmul skipped: no python with torch+CUDA in the image (run it after setup)"; fi

[ "$fail" = 0 ] && echo "HOST_CHECK PASS" || { echo "HOST_CHECK FAIL"; exit 1; }
