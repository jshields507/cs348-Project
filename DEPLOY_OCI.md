# Deploying to an Oracle Cloud (OCI) compute instance

Assumes an **Ubuntu 22.04/24.04** instance (login user `ubuntu`) and that this repo's root (the folder containing `manage.py`) is cloned to `/opt/cs348`. Replace `YOUR.PUBLIC.IP` with the instance's public IP. Oracle Linux differs in a few places; see the end.

## 1. Open the network (two separate firewalls)
1. **OCI console:** Networking → Virtual Cloud Networks → your VCN → the instance's subnet → **Security List** (or the instance's Network Security Group) → **Add Ingress Rule**: Source CIDR `0.0.0.0/0`, IP protocol TCP, destination port `80` (add `443` if you will use HTTPS).
2. **Inside the instance.** Oracle's Ubuntu images ship with iptables rules that reject new connections, so the console rule alone is not enough:
   ```bash
   sudo iptables -I INPUT -p tcp --dport 80 -m conntrack --ctstate NEW -j ACCEPT
   sudo netfilter-persistent save
   ```

## 2. Install system packages (and swap on small instances)
```bash
sudo apt update && sudo apt install -y python3-venv python3-pip nginx git
# Only if the instance has 1 GB RAM (pip installing pandas/scikit-learn can run out of memory):
sudo fallocate -l 2G /swapfile && sudo chmod 600 /swapfile && sudo mkswap /swapfile && sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
```

## 3. Get the code and install dependencies
Use `/opt`, not your home folder: on recent Ubuntu, home directories are not readable by nginx, which makes static files return 403.
```bash
sudo mkdir -p /opt/cs348 && sudo chown ubuntu:ubuntu /opt/cs348
git clone <YOUR_GITHUB_URL> /opt/cs348
cd /opt/cs348
python3 -m venv venv
./venv/bin/pip install -r requirements.txt
```

## 4. Configure the environment
```bash
sudo cp deploy/cs348.env.example /etc/cs348.env
sudo nano /etc/cs348.env          # set a real secret key and your public IP
sudo chmod 600 /etc/cs348.env
```
Generate a key with: `python3 -c "import secrets; print(secrets.token_urlsafe(50))"`.
`DJANGO_DEBUG=0` makes the app refuse to start with the development key, on purpose.

## 5. Create the database and static files
Load the variables for these one-off commands:
```bash
cd /opt/cs348
set -a; source /etc/cs348.env; set +a
./venv/bin/python manage.py makemigrations workbench   # skip if migration files are committed
./venv/bin/python manage.py migrate
./venv/bin/python manage.py seed_modeltypes
./venv/bin/python manage.py collectstatic --noinput
./venv/bin/python manage.py createsuperuser
```

## 6. Run it with gunicorn (systemd) behind nginx
```bash
sudo cp deploy/cs348.service /etc/systemd/system/cs348.service
sudo systemctl daemon-reload
sudo systemctl enable --now cs348
sudo cp deploy/nginx-cs348.conf /etc/nginx/sites-available/cs348
sudo ln -sf /etc/nginx/sites-available/cs348 /etc/nginx/sites-enabled/cs348
sudo rm -f /etc/nginx/sites-enabled/default
sudo nginx -t && sudo systemctl reload nginx
```
Open `http://YOUR.PUBLIC.IP/`. Check from the server with `curl -I http://127.0.0.1:8000/`.

## 7. Updating after you push changes
```bash
cd /opt/cs348 && git pull
./venv/bin/pip install -r requirements.txt
set -a; source /etc/cs348.env; set +a
./venv/bin/python manage.py migrate && ./venv/bin/python manage.py collectstatic --noinput
sudo systemctl restart cs348
```

## Troubleshooting
| Symptom | Likely cause |
|---|---|
| Browser times out | Step 1: missing OCI ingress rule or the iptables rule |
| 502 Bad Gateway | gunicorn is down: `sudo systemctl status cs348`, `journalctl -u cs348 -n 50` |
| 400 Bad Request | IP/host missing from `DJANGO_ALLOWED_HOSTS` |
| 403 CSRF failure on forms | `DJANGO_CSRF_TRUSTED_ORIGINS` needs the scheme, e.g. `http://1.2.3.4` |
| Admin has no styling | `collectstatic` not run, or the project is under a folder nginx cannot read |
| 413 on upload | `client_max_body_size` missing from the nginx site |
| Worker timeout / 504 while training | raise `--timeout` in the service and `proxy_read_timeout` in nginx |
| "attempt to write a readonly database" | `/opt/cs348` (the folder, not only the file) must be writable by `ubuntu` |

## Database
The app uses SQLite. The database is the file `/opt/cs348/db.sqlite3` on the instance; show it with `ls -l /opt/cs348/db.sqlite3` over SSH.

## HTTPS (optional)
Needs a domain name pointing at the instance. Install certbot (`sudo apt install -y certbot python3-certbot-nginx`), run `sudo certbot --nginx -d your.domain`, open port 443 in both firewalls, and change `DJANGO_CSRF_TRUSTED_ORIGINS` to `https://your.domain`.

## Oracle Linux instead of Ubuntu
Login user is `opc`. Use `dnf` instead of `apt`, `sudo firewall-cmd --permanent --add-service=http && sudo firewall-cmd --reload` instead of iptables, and `sudo setsebool -P httpd_can_network_connect 1` so nginx may proxy to gunicorn. Change `User=`/`Group=` in the service file to `opc`.
