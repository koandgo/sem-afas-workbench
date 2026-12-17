"""Store (or remove) the Claude API key used by baselines/claude_agents.py.

    .venv\\Scripts\\python.exe scripts\\set_claude_key.py
    .venv\\Scripts\\python.exe scripts\\set_claude_key.py --remove

The key is typed into a hidden prompt and kept by the operating system's credential
store (Windows Credential Manager). It is never printed or written to a project file.
"""

import getpass
import sys

import anthropic
import keyring

SERVICE, USER = "sem-fastgym", "anthropic-api-key"

if __name__ == "__main__":
    if "--remove" in sys.argv:
        if keyring.get_password(SERVICE, USER):
            keyring.delete_password(SERVICE, USER)
        print("Key removed from this computer.")
        raise SystemExit
    print("Paste your Claude API key, then press Enter. Nothing will appear as you paste.")
    key = getpass.getpass("Key: ").strip()
    if not key.startswith("sk-ant-"):
        raise SystemExit("That doesn't look like a Claude API key (they start with sk-ant-). Nothing was saved.")
    if key.count("sk-ant-") > 1:
        raise SystemExit("That has the start of a key in it twice, so something extra was typed or pasted. "
                         "Nothing was saved. Run this again and paste once.")
    print("Checking the key with Claude (free)...")
    try:
        anthropic.Anthropic(api_key=key, base_url="https://api.anthropic.com").models.list(limit=1)
    except anthropic.AuthenticationError:
        raise SystemExit("Claude did not accept that key. Nothing was saved. Copy it again and retry.")
    except anthropic.APIError as e:
        print(f"Could not check it ({type(e).__name__}); saving it anyway.")
    keyring.set_password(SERVICE, USER, key)
    print("Saved. You can close this tab.")
