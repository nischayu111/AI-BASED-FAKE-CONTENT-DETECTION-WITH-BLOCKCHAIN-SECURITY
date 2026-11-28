"""Create .env from .env.example with the admin email you choose and a random admin password (printed once)."""
import re
import secrets
import sys
from pathlib import Path

root = Path(__file__).resolve().parent.parent
env, ex = root / ".env", root / ".env.example"
if env.exists():
    print(".env already exists - leaving it untouched.")
    sys.exit(0)
default = "admin@fakeguard.local"
email = default
if sys.stdin.isatty():
    entered = input(f"Admin email [{default}]: ").strip().lower()
    if entered:
        if not re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", entered):
            print("That does not look like an email; using the default.")
        else:
            email = entered
pw = secrets.token_urlsafe(12)
text = ex.read_text().replace("__GENERATED__", pw).replace(default, email)
env.write_text(text)
print("Created .env")
print(f"Initial admin login ->  email: {email}   password: {pw}")
print("Save this password now; it is stored only in .env.")
