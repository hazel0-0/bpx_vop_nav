#!/usr/bin/env bash
# Idempotently stop any VOP-Nav process and ensure all 5 SRU services are active.
set -euo pipefail
pkill -f "vop_nav_node" 2>/dev/null || true
pkill -f "vop_nav_goal" 2>/dev/null || true
sleep 0.5
systemctl --user start lightnav-bpx-stack.service sru-realsense.service sru-livox.service sru-fastlio.service sru-control.service
echo "SRU services status:"
for svc in lightnav-bpx-stack.service sru-realsense.service sru-livox.service sru-fastlio.service sru-control.service; do
    printf "  %-30s %s\n" "$svc" "$(systemctl --user is-active "$svc" || true)"
done
