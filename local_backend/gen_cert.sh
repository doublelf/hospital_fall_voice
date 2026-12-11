#!/bin/bash
# 生成自签 HTTPS 证书 (浏览器麦克风需要安全上下文).
#
#   ./gen_cert.sh [输出目录] [额外的 IP/DNS]
#   ./gen_cert.sh                          # 默认 certs/ + 本机所有 IP
#   ./gen_cert.sh certs 192.168.14.91     # 指定目录 + 额外 SAN
#
# 产物:
#   certs/cert.pem   证书
#   certs/key.pem    私钥
#
# 用法:
#   python3 server.py --ssl-certfile certs/cert.pem --ssl-keyfile certs/key.pem
#
# 注意: 自签证书浏览器会告警, 首次需手动点"高级 -> 继续访问".
#       若要免告警, 用 mkcert 生成并把 CA 装进客户端系统信任库.

set -euo pipefail

OUT_DIR="${1:-certs}"
EXTRA_SAN="${2:-}"

command -v openssl >/dev/null 2>&1 || { echo "[ERROR] openssl not found"; exit 1; }

mkdir -p "$OUT_DIR"
CERT="$OUT_DIR/cert.pem"
KEY="$OUT_DIR/key.pem"

if [ -f "$CERT" ] && [ -f "$KEY" ]; then
    echo "[INFO] 证书已存在: $CERT"
    echo "[INFO] 如需重建, 先删除: rm -f $CERT $KEY"
    exit 0
fi

# 收集本机所有 IPv4 + 需要额外加入的地址
IPS=""
for ip in $(ip -4 -o addr show 2>/dev/null | awk '{print $4}' | cut -d/ -f1 | sort -u); do
    IPS="$IPS IP:$ip"
done
if [ -n "$EXTRA_SAN" ]; then
    for extra in $(echo "$EXTRA_SAN" | tr ',' ' '); do
        case "$extra" in
            *.*.*.*)  IPS="$IPS IP:$extra" ;;
            *)       IPS="$IPS DNS:$extra" ;;
        esac
    done
fi

SAN="DNS:localhost${IPS}"

echo "[INFO] 生成自签证书 ..."
echo "[INFO] SAN = $SAN"

cat > "$OUT_DIR/openssl.cnf" << EOF
[req]
default_bits       = 2048
prompt             = no
default_md         = sha256
distinguished_name = dn
req_extensions     = v3_req

[dn]
C  = CN
ST = Guangdong
L  = Shenzhen
O  = mefall
CN = mefall-local

[v3_req]
basicConstraints = critical, CA:FALSE
keyUsage         = critical, digitalSignature, keyEncipherment
extendedKeyUsage = serverAuth
subjectAltName   = $SAN
EOF

openssl req -x509 -nodes -newkey rsa:2048 \
    -keyout "$KEY" -out "$CERT" \
    -days 825 -config "$OUT_DIR/openssl.cnf" \
    -extensions v3_req 2>/dev/null

chmod 600 "$KEY"
chmod 644 "$CERT"

echo "[INFO] 完成:"
echo "   证书: $CERT"
echo "   私钥: $KEY"
echo "   生效: $(openssl x509 -in "$CERT" -noout -dates | head -1)"
echo
echo "[INFO] 启动后端 (HTTP 8000 + HTTPS 8443):"
echo "   python3 server.py --ssl-certfile $CERT --ssl-keyfile $KEY"
echo "[INFO] 浏览器访问: https://$(hostname -I 2>/dev/null | awk '{print $1}'):8443"
