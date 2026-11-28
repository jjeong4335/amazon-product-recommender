# Deploying to AWS EC2

One VM runs the whole stack with docker compose: Caddy (HTTPS) → Next.js → FastAPI → PostgreSQL + pgvector.
Only ports 80 and 443 are public. The database and the API are reachable only inside the compose network.

The model is not retrained on the server. The serving tables (precomputed recommendations, item
neighbours, fallback list, title embeddings) are exported from the database that produced the numbers in
the main README and restored on the server. User accounts and wishlists are not copied.

## 1. Instance (AWS console)
- EC2 → Launch instance: **Ubuntu Server 24.04 LTS**, **t3.medium** (2 vCPU, 4 GB; building the images needs the memory), 20 GB gp3.
- Key pair: create one and keep the `.pem` file (`chmod 400 key.pem`).
- Security group, inbound: SSH 22 from *My IP*; HTTP 80 and HTTPS 443 from anywhere.
- Elastic IP: allocate one and associate it with the instance **before step 3**, so the address in the HTTPS certificate doesn't change.

## 2. Export the serving data (on the machine that ran export_serving.py and embed_items.py)
```bash
docker compose exec -T db pg_dump -U recsys -Fc --exclude-table-data=users --exclude-table-data=wishlist recsys > ~/recsys.dump
scp -i key.pem ~/recsys.dump ubuntu@<elastic-ip>:~
```

## 3. Start the stack (on the server)
```bash
ssh -i key.pem ubuntu@<elastic-ip>
curl -fsSL https://raw.githubusercontent.com/jjeong4335/amazon-recsys/main/deploy/setup.sh | bash
```
`setup.sh` installs Docker, clones the repo and writes `deploy/.env` with a random JWT secret and
database password (on the server only). It then builds and starts the stack. The site address is
`<ip-with-dashes>.sslip.io`, a hostname that resolves to the IP, so Caddy can get a Let's Encrypt
certificate without a domain.

## 4. Load the data (on the server)
```bash
cd ~/amazon-recsys
sudo docker compose -f deploy/docker-compose.prod.yml exec -T db \
  pg_restore -U recsys -d recsys --clean --if-exists --no-owner < ~/recsys.dump
curl -s https://$(grep SITE_ADDRESS deploy/.env | cut -d= -f2)/api/health
```

## Update / stop
```bash
bash deploy/setup.sh                                          # pull and rebuild; data is kept
sudo docker compose -f deploy/docker-compose.prod.yml down    # stop (data kept in the volume)
```
Stop the instance in the console when the demo isn't needed. A stopped instance isn't billed for compute.
The Elastic IP and the disk are still billed while the instance is stopped. Release the Elastic IP when done.
