#!/usr/bin/env bash
set -euo pipefail

# 用法: ./pack_linux.sh [cpu|cuda|rocm]（不传参数则自动探测本机显卡）
BIN_NAME="vocab-imageprep" # 如果你的下游二进制可执行文件叫别的名字，改这里
TARGET_ARCH="${1:-auto}"

if [[ "$TARGET_ARCH" == "auto" ]]; then
    if [[ -e "/dev/nvidiactl" ]] || grep -qi "0x10de" /sys/bus/pci/devices/*/vendor 2>/dev/null; then
        TARGET_ARCH="cuda"
    elif [[ -e "/dev/kfd" ]] || grep -qi "0x1002" /sys/bus/pci/devices/*/vendor 2>/dev/null; then
        TARGET_ARCH="rocm"
    else
        TARGET_ARCH="cpu"
    fi
fi

SRC_LIB_DIR="environment/linux-x64-${TARGET_ARCH}"
if [[ ! -d "$SRC_LIB_DIR" ]]; then
    echo "错误: 找不到动态库目录 $SRC_LIB_DIR"
    exit 1
fi

echo "==> [1/3] 编译 Release 版本 (${TARGET_ARCH})..."
cargo build --release

DIST_DIR="dist/${BIN_NAME}-linux-x64-${TARGET_ARCH}"
rm -rf "$DIST_DIR"
mkdir -p "$DIST_DIR"

echo "==> [2/3] 复制可执行文件与 ONNX Runtime 动态库..."
cp "target/release/${BIN_NAME}" "$DIST_DIR/"
# 使用 -a 保留 .so 软链接（如 libonnxruntime.so -> libonnxruntime.so.1.20.0）
cp -a "${SRC_LIB_DIR}/"*.so* "$DIST_DIR/"

cat << 'EOF' > "${DIST_DIR}/start.sh"
#!/usr/bin/env bash
set -euo pipefail

APP_DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"

# 1. 确保 libonnxruntime.so 能加载同级目录下的 providers_cuda / providers_rocm / providers_shared
export LD_LIBRARY_PATH="${APP_DIR}:${LD_LIBRARY_PATH:-}"
# 2. 显式指定主库路径，跳过内部多级探测
export ORT_DYLIB_PATH="${APP_DIR}/libonnxruntime.so"

exec "${APP_DIR}/vocab-imageprep" "$@"
EOF

# 同步替换启动脚本里的二进制名称
sed -i "s/vocab-imageprep/${BIN_NAME}/g" "${DIST_DIR}/start.sh"
chmod +x "${DIST_DIR}/start.sh" "${DIST_DIR}/${BIN_NAME}"

echo "==> [3/3] 生成发布压缩包..."
tar -czf "${DIST_DIR}.tar.gz" -C "dist" "$(basename "$DIST_DIR")"
echo "完成: ${DIST_DIR}.tar.gz"
