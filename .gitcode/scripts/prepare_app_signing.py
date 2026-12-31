#!/usr/bin/env python3
"""Generate a local-only ModelDock signing profile from CI secrets."""

import json
import os
from pathlib import Path


def main():
    required = [
        "APP_SIGN_KEY_ALIAS",
        "APP_SIGN_KEY_PASSWORD",
        "APP_SIGN_STORE_PASSWORD",
        "APP_SIGN_CERT_PATH",
        "APP_SIGN_PROFILE_PATH",
        "APP_SIGN_STORE_PATH",
        "APP_SIGN_OUTPUT",
    ]
    missing = [name for name in required if not os.environ.get(name)]
    if missing:
        raise SystemExit("Missing signing inputs: " + ", ".join(missing))

    password_values = {
        "keyPassword": os.environ["APP_SIGN_KEY_PASSWORD"],
        "storePassword": os.environ["APP_SIGN_STORE_PASSWORD"],
    }
    encrypted_path = os.environ.get("APP_SIGN_ENCRYPTED_PASSWORDS")
    if encrypted_path:
        password_values = json.loads(Path(encrypted_path).read_text())

    profile = {
        "app": {
            "signingConfigs": [
                {
                    "name": "default",
                    "type": "HarmonyOS",
                    "material": {
                        "certpath": os.environ["APP_SIGN_CERT_PATH"],
                        "keyAlias": os.environ["APP_SIGN_KEY_ALIAS"],
                        "keyPassword": password_values["keyPassword"],
                        "profile": os.environ["APP_SIGN_PROFILE_PATH"],
                        "signAlg": "SHA256withECDSA",
                        "storeFile": os.environ["APP_SIGN_STORE_PATH"],
                        "storePassword": password_values["storePassword"],
                    },
                }
            ],
            "products": [
                {
                    "name": "default",
                    "targetSdkVersion": "6.1.0(23)",
                    "compatibleSdkVersion": "6.1.0(23)",
                    "runtimeOS": "HarmonyOS",
                    "buildOption": {
                        "strictMode": {
                            "caseSensitiveCheck": True,
                            "useNormalizedOHMUrl": True,
                        },
                        "packOptions": {"appWithSignedPkg": True},
                    },
                    "signingConfig": "default",
                }
            ],
            "buildModeSet": [{"name": "debug"}, {"name": "release"}],
        },
        "modules": [
            {
                "name": "entry",
                "srcPath": "./entry",
                "targets": [
                    {
                        "name": "default",
                        "applyToProducts": ["default"],
                    }
                ],
            }
        ],
    }
    output = Path(os.environ["APP_SIGN_OUTPUT"])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(profile, indent=2) + "\n")
    output.chmod(0o600)
    print(f"Wrote local signing profile: {output}")


if __name__ == "__main__":
    main()
