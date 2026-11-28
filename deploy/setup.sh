#!/usr/bin/env bash
# One-time setup on a fresh Ubuntu 24.04 EC2 instance, then (re)start the stack.
#   curl -fsSL https://raw.githubusercontent.com/jjeong4335/amazon-recsys/main/deploy/setup.sh | bash
set -euo pipefail

if ! command -v docker >/dev/null; then
  sudo apt-get update -y
  sudo apt-get install -y docker.io docker-compose-v2 git
fi
[ -d "$HOME/amazon-recsys" ] || git clone https://github.com/jjeong4335/amazon-recsys.git "$HOME/amazon-recsys"
cd "$HOME/amazon-recsys"
git pull --ff-only

ENV=deploy/.env
if [ ! -f "$ENV" ]; then
  IP=$(curl -fsS https://checkip.amazonaws.com)
  umask 077
  {
    echo "SITE_ADDRESS=${IP//./-}.sslip.io"
    echo "JWT_SECRET=$(openssl rand -hex 32)"
    echo "POSTGRES_PASSWORD=$(openssl rand -hex 24)"
  } > "$ENV"
  echo "created $ENV (secrets stay on this server)"
fi

sudo docker compose -f deploy/docker-compose.prod.yml up -d --build
echo
echo "Site: https://$(grep SITE_ADDRESS "$ENV" | cut -d= -f2)"
echo "Load data: see deploy/README.md (step 4)"
