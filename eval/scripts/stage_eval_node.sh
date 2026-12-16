#!/usr/bin/env bash
# Stage all 9 simulation venvs, assets, Isaac templates, and the RPent repo into /dev/shm/rpent_eval.
# Safe & idempotent on a dedicated eval node. Never modifies the source RPent checkout.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${RPENT_PUBLIC_ROOT:?Set RPENT_PUBLIC_ROOT=/path/to/shared_root containing envs/, assets/, repos/}"
STAGE="${RPENT_EVAL_STAGE:-/dev/shm/rpent_eval}"
WORKTREE="${RPENT_EVAL_WORKTREE:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
ROBOPAINT_OOD_SRC="${ROBOPAINT_OOD_SRC:-$ROOT/assets/robopaint/robopaint-test-ood-30-v1}"

ALL_VENVS=(sam3 libero metaworld maniskill robopaint robopaint-reward robolab robodojo robotwin)

echo "[$(date '+%H:%M:%S')] Staging 9-env simulation eval runtime on $(hostname) -> ${STAGE}"
echo "  WORKTREE=${WORKTREE}"

# 0. Ensure 580.178.04 userspace OpenGL/EGL/Vulkan/RTCore libraries are present (idempotent)
if [ -x "$ROOT/assets/debs/nvidia_gl_580/install_nvidia_gl_580.sh" ]; then
  bash "$ROOT/assets/debs/nvidia_gl_580/install_nvidia_gl_580.sh" >/dev/null 2>&1 || true
fi

# Clean stale Carbonite / Isaac shared-memory lock files before staging
rm -f /dev/shm/sem.carbonite-* /dev/shm/carbonite-* /dev/shm/carb-RStringInternals-* 2>/dev/null || true

mkdir -p "$STAGE/envs" "$STAGE/assets/robopaint" "$STAGE/repos" "$STAGE/logs" "$STAGE/pids" \
         "$STAGE/configs" "$STAGE/tmp_robopaint" \
         "$STAGE/isaac_caches/templates" "$STAGE/isaac_caches/shared_texturecache"

# 1. Atomically reuse intact staged venvs/assets from /dev/shm/rpent_h100 if present (0 extra RAM)
if [ -d /dev/shm/rpent_h100 ]; then
  echo "[$(date '+%H:%M:%S')] Reusing staged assets/venvs from /dev/shm/rpent_h100 via atomic tmpfs mv..."
  for sub in .python "${ALL_VENVS[@]}"; do
    if [ -d "/dev/shm/rpent_h100/envs/$sub" ] && [ ! -e "$STAGE/envs/$sub" ]; then
      mv "/dev/shm/rpent_h100/envs/$sub" "$STAGE/envs/$sub"
    fi
  done
  for sub in isaac_nucleus libero libero-config maniskill robotwin robouniverse sam3.pt; do
    if [ -e "/dev/shm/rpent_h100/assets/$sub" ] && [ ! -e "$STAGE/assets/$sub" ]; then
      mv "/dev/shm/rpent_h100/assets/$sub" "$STAGE/assets/$sub"
    fi
  done
  for sub in runtime models; do
    if [ -d "/dev/shm/rpent_h100/assets/robopaint/$sub" ] && [ ! -e "$STAGE/assets/robopaint/$sub" ]; then
      mv "/dev/shm/rpent_h100/assets/robopaint/$sub" "$STAGE/assets/robopaint/$sub"
    fi
  done
  if [ -d /dev/shm/rpent_h100/repos/RoboLab ] && [ ! -e "$STAGE/repos/RoboLab" ]; then
    mv /dev/shm/rpent_h100/repos/RoboLab "$STAGE/repos/RoboLab"
  fi
  if [ -d /dev/shm/rpent_h100/RLinf ] && [ ! -e "$STAGE/repos/RLinf" ]; then
    mv /dev/shm/rpent_h100/RLinf "$STAGE/repos/RLinf"
  fi
  for sub in robolab robouniverse robodojo; do
    if [ -d "/dev/shm/rpent_h100/isaac_caches/templates/$sub" ] && [ ! -e "$STAGE/isaac_caches/templates/$sub" ]; then
      mv "/dev/shm/rpent_h100/isaac_caches/templates/$sub" "$STAGE/isaac_caches/templates/$sub"
    fi
  done
  if [ -d /dev/shm/rpent_h100/isaac_caches/shared_texturecache ]; then
    cp -an /dev/shm/rpent_h100/isaac_caches/shared_texturecache/. "$STAGE/isaac_caches/shared_texturecache/" 2>/dev/null || true
  fi
  rm -rf /dev/shm/rpent_h100
fi

# 2. Refresh RPent from independent eval worktree (always up-to-date, zero GPFS reads during rollout)
rm -rf "$STAGE/repos/RPent"
mkdir -p "$STAGE/repos/RPent"
tar -C "$WORKTREE" --exclude=.git --exclude=__pycache__ --exclude=.pytest_cache -cf - . | tar -C "$STAGE/repos/RPent" -xf -

copy_dir_if_missing() {
  local src="$1" dst="$2"
  if [ ! -e "$dst" ]; then
    echo "  staging $src -> $dst"
    cp -a "$src" "$dst"
  fi
}

copy_repo_if_missing() {
  local rname="$1"
  if [ ! -d "$STAGE/repos/$rname" ]; then
    echo "  staging repo $rname"
    mkdir -p "$STAGE/repos/$rname"
    tar -C "$ROOT/repos/$rname" --exclude=.git --exclude=__pycache__ -cf - . | tar -C "$STAGE/repos/$rname" -xf -
  fi
}

# 3. Stage any missing venvs, repos, assets, and Isaac caches in parallel
(
  copy_dir_if_missing "$ROOT/envs/.python" "$STAGE/envs/.python" &
  for v in "${ALL_VENVS[@]}"; do
    copy_dir_if_missing "$ROOT/envs/$v" "$STAGE/envs/$v" &
  done
  for r in IsaacLab RLinf RoboLab curobo; do
    copy_repo_if_missing "$r" &
  done
  copy_dir_if_missing "$ROOT/models/sam3/sam3.pt" "$STAGE/assets/sam3.pt" &
  for a in isaac_nucleus libero libero-config maniskill robodojo robotwin robouniverse; do
    copy_dir_if_missing "$ROOT/assets/$a" "$STAGE/assets/$a" &
  done
  copy_dir_if_missing "$ROOT/assets/robopaint/runtime" "$STAGE/assets/robopaint/runtime" &
  copy_dir_if_missing "$ROOT/assets/robopaint/models" "$STAGE/assets/robopaint/models" &
  if [ -d "$ROBOPAINT_OOD_SRC" ]; then
    copy_dir_if_missing "$ROBOPAINT_OOD_SRC" "$STAGE/assets/robopaint/robopaint-test-ood-30-v1" &
  fi
  copy_dir_if_missing "$ROOT/assets/robodojo_mesh_store" "$STAGE/isaac_caches/robodojo_mesh_store" &
  if [ ! -d "$STAGE/isaac_caches/templates/robodojo" ]; then
    tar -C "$STAGE/isaac_caches/templates" -xf "$ROOT/assets/pear_isaac_templates/robodojo.tar" &
  fi
  if [ ! -d "$STAGE/isaac_caches/templates/robolab" ]; then
    tar -C "$STAGE/isaac_caches/templates" -xf "$ROOT/assets/pear_isaac_templates/robolab.tar" &
  fi
  wait
)

ln -sfn "$STAGE/repos/RPent" "$STAGE/RPent"
ln -sfn "$STAGE/repos/RLinf" "$STAGE/RLinf"
ln -sfn "$STAGE/repos/IsaacLab" "$STAGE/IsaacLab"
ln -sfn "$STAGE/repos/RoboLab" "$STAGE/RoboLab"
ln -sfn "$STAGE/repos/curobo" "$STAGE/curobo"

# Fix .python symlinks
for link in "$STAGE/envs/.python/"*; do
  if [ -L "$link" ]; then
    tgt=$(readlink "$link")
    for old_r in "$ROOT" "/dev/shm/rpent_h100" "/dev/shm/rpent_eval_3x5"; do
      if [[ "$tgt" == "$old_r"* ]]; then
        ln -sfn "${tgt/#$old_r/$STAGE}" "$link"
      fi
    done
  fi
done

# 4. Rewrite all 9 staged venvs to point strictly to $STAGE
echo "[$(date '+%H:%M:%S')] Rewriting staged venv paths -> ${STAGE}..."
/opt/venv/reason/bin/python - <<PY
from pathlib import Path
import sys

stage = Path("$STAGE")
root = "$ROOT"
sys.path.insert(0, str(stage / "repos" / "RPent"))
from tools.rl.stage_shm import rewrite_staged_venv

old_roots = [
    f"{root}/repos",
    root,
    "/dev/shm/rpent_h100/repos",
    "/dev/shm/rpent_h100",
    "/dev/shm/rpent_eval_3x5/repos",
    "/dev/shm/rpent_eval_3x5",
]

for v in [
    "sam3",
    "libero",
    "metaworld",
    "maniskill",
    "robopaint",
    "robopaint-reward",
    "robolab",
    "robodojo",
    "robotwin",
]:
    vdir = stage / "envs" / v
    src_cfg = Path(root) / "envs" / v / "pyvenv.cfg"
    if src_cfg.is_file():
        (vdir / "pyvenv.cfg").write_text(src_cfg.read_text(encoding="utf-8"), encoding="utf-8")
    rw = rewrite_staged_venv(
        vdir,
        stage_root=stage,
        staged_python_home=None,
        staged_rpent=stage / "repos" / "RPent",
        staged_rlinf=stage / "repos" / "RLinf",
        old_roots=old_roots,
    )
    for fp in vdir.glob("lib/python*/site-packages/*editable*.py"):
        txt = fp.read_text(encoding="utf-8", errors="ignore")
        orig = txt
        for repo_name in ("IsaacLab", "RoboLab", "RPent", "RLinf", "curobo"):
            txt = txt.replace(f"{stage}/{repo_name}", f"{stage}/repos/{repo_name}")
            for old_p in (root, "/dev/shm/rpent_h100", "/dev/shm/rpent_eval_3x5"):
                txt = txt.replace(f"{old_p}/repos/{repo_name}", f"{stage}/repos/{repo_name}")
                txt = txt.replace(f"{old_p}/{repo_name}", f"{stage}/repos/{repo_name}")
        if txt != orig:
            fp.write_text(txt, encoding="utf-8")
    print(f"  rewrote {v}: {len(rw)} files")

for tpl in (stage / "isaac_caches" / "templates").glob("*"):
    if not tpl.is_dir():
        continue
    tc = tpl / "xdg_cache" / "ov" / "texturecache"
    if tc.is_symlink():
        tc.unlink()
        tc.symlink_to(stage / "isaac_caches" / "shared_texturecache")
PY

for v in "${ALL_VENVS[@]}"; do
  for link in "$STAGE/envs/$v/bin/"python*; do
    if [ -L "$link" ]; then
      tgt=$(readlink "$link")
      for old_r in "$ROOT" "/dev/shm/rpent_h100" "/dev/shm/rpent_eval_3x5"; do
        if [[ "$tgt" == "$old_r"* ]]; then
          ln -sfn "${tgt/#$old_r/$STAGE}" "$link"
        fi
      done
    fi
  done
done

# Rewrite libero-config and robodojo curobo.yml paths into $STAGE
sed -i "s|$ROOT/envs/libero|$STAGE/envs/libero|g; s|$ROOT/assets/libero|$STAGE/assets/libero|g; s|/dev/shm/rpent_h100/envs/libero|$STAGE/envs/libero|g; s|/dev/shm/rpent_h100/assets/libero|$STAGE/assets/libero|g" \
  "$STAGE/assets/libero-config/config.yaml"

if [ -f "$STAGE/assets/robodojo/Assets/Robots/x5/curobo.yml" ]; then
  sed -i "s|$ROOT/assets/robodojo|$STAGE/assets/robodojo|g; s|/dev/shm/rpent_h100/assets/robodojo|$STAGE/assets/robodojo|g" \
    "$STAGE/assets/robodojo/Assets/Robots/x5/curobo.yml"
fi

# 5. Strict verification of all 9 staged venvs (zero shared-FS leaks)
for v in "${ALL_VENVS[@]}"; do
  PYTHONPATH="$STAGE/repos/RPent" "$STAGE/envs/$v/bin/python" -c "
import sys, robots
assert sys.executable.startswith('$STAGE'), sys.executable
assert robots.__file__.startswith('$STAGE/repos/RPent/'), robots.__file__
print('  VERIFIED $v ->', robots.__file__)
"
  if grep -q "$ROOT" "$STAGE/envs/$v/pyvenv.cfg"; then
    echo "ERROR: $ROOT leaked in $v/pyvenv.cfg" >&2; exit 1
  fi
done

# 6. Optionally start headless Xorg ONLY on the designated non-Isaac GPU (ROBOPAINT_XORG_GPU)
if [ -n "${ROBOPAINT_XORG_GPU:-}" ]; then
  GPU_ID="$ROBOPAINT_XORG_GPU"
  DISP=$((100 + GPU_ID))
  if [ ! -S "/tmp/.X11-unix/X${DISP}" ]; then
    if [ ! -x /usr/lib/xorg/Xorg ] && [ -d "$ROOT/assets/debs/xorg" ]; then
      DEBIAN_FRONTEND=noninteractive dpkg -i "$ROOT/assets/debs/xorg/"*.deb >/dev/null 2>&1 || true
    fi
    BUS_HEX=$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader -i "$GPU_ID" | tr -d ' ')
    # Convert 00000000:BB:DD.F -> PCI:dec(BB):dec(DD):dec(F)
    BUS_PCI=$(python3 -c "
b = '$BUS_HEX'.split(':')
bus = int(b[-2], 16)
dev, fn = b[-1].split('.')
print(f'PCI:{bus}:{int(dev, 16)}:{int(fn)}')
")
    XORG_CONF="/tmp/xorg-eval-gpu${GPU_ID}.conf"
    cat > "$XORG_CONF" <<XEOF
Section "Device"
    Identifier "Device${GPU_ID}"
    Driver "nvidia"
    BusID "${BUS_PCI}"
    Option "Interactive" "0"
    Option "AllowEmptyInitialConfiguration" "True"
    Option "UseDisplayDevice" "None"
EndSection
Section "Screen"
    Identifier "Screen${GPU_ID}"
    Device "Device${GPU_ID}"
    DefaultDepth 24
    SubSection "Display"
        Depth 24
        Virtual 1280 720
    EndSubSection
EndSection
XEOF
    setsid nohup /usr/lib/xorg/Xorg ":${DISP}" -config "$XORG_CONF" -noreset -nolisten tcp -logfile "/tmp/xorg-eval-gpu${GPU_ID}.log" </dev/null >/dev/null 2>&1 &
    sleep 2
    echo "[$(date '+%H:%M:%S')] Started headless Xorg :${DISP} on GPU ${GPU_ID} (${BUS_PCI}, Interactive=0)"
  else
    echo "[$(date '+%H:%M:%S')] Reusing existing headless Xorg :${DISP} on GPU ${GPU_ID}"
  fi
fi

echo "[$(date '+%H:%M:%S')] 9-Env eval staging complete!"
df -h /dev/shm
