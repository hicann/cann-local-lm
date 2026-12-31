#!/usr/bin/env bash
# Generate CI-only signing material from the public OpenHarmony SDK test key.
# This is NOT a Developer ID identity and must not be used for publication.
set -euo pipefail

WORKSPACE="${1:?workspace path required}"
CLT="${CLT:-/opt/ndktools/command-line-tools}"
LIB="$CLT/sdk/default/openharmony/toolchains/lib"
SIGN_DIR="$WORKSPACE/.ci-signing"
BUNDLE_NAME="com.hm_cannlocal.modelservicemgr"
PUBLIC_TEST_PASSWORD="123456"

for f in OpenHarmony.p12 OpenHarmonyProfileRelease.pem UnsgnedReleasedProfileTemplate.json hap-sign-tool.jar; do
    test -f "$LIB/$f" || { echo "ERROR: missing bundled test signing file: $LIB/$f" >&2; exit 1; }
done

mkdir -p "$SIGN_DIR"
chmod 700 "$SIGN_DIR"
cp -f "$LIB/OpenHarmony.p12" "$SIGN_DIR/OpenHarmony.p12"
chmod 600 "$SIGN_DIR/OpenHarmony.p12"

# sign-app requires a full cert chain: leaf + intermediate CA + root CA.
: > "$SIGN_DIR/application-release.cer"
for alias in "openharmony application release" "openharmony application ca" "openharmony application root ca"; do
    keytool -exportcert -rfc \
        -alias "$alias" \
        -keystore "$LIB/OpenHarmony.p12" \
        -storepass "$PUBLIC_TEST_PASSWORD" -storetype PKCS12 \
        -file "$SIGN_DIR/chain-part.cer"
    cat "$SIGN_DIR/chain-part.cer" >> "$SIGN_DIR/application-release.cer"
done
rm -f "$SIGN_DIR/chain-part.cer"

python3 - "$LIB/UnsgnedReleasedProfileTemplate.json" "$SIGN_DIR/profile-unsigned.json" "$BUNDLE_NAME" <<'PY'
import json
import sys
from pathlib import Path

source, output, bundle_name = sys.argv[1:]
profile = json.loads(Path(source).read_text())
profile["bundle-info"]["bundle-name"] = bundle_name
profile["validity"] = {"not-before": 1600000000, "not-after": 2000000000}
Path(output).write_text(json.dumps(profile, indent=2) + "\n")
PY

java -jar "$LIB/hap-sign-tool.jar" sign-profile \
    -keyAlias "openharmony application profile release" \
    -signAlg "SHA256withECDSA" \
    -mode "localSign" \
    -profileCertFile "$LIB/OpenHarmonyProfileRelease.pem" \
    -inFile "$SIGN_DIR/profile-unsigned.json" \
    -outFile "$SIGN_DIR/application-release.p7b" \
    -keystoreFile "$LIB/OpenHarmony.p12" \
    -keyPwd "$PUBLIC_TEST_PASSWORD" \
    -keystorePwd "$PUBLIC_TEST_PASSWORD"

java -jar "$LIB/hap-sign-tool.jar" verify-profile \
    -inFile "$SIGN_DIR/application-release.p7b" \
    -outFile "$SIGN_DIR/profile-verified.json"

export APP_SIGN_CERT_PATH="$SIGN_DIR/application-release.cer"
export APP_SIGN_PROFILE_PATH="$SIGN_DIR/application-release.p7b"
export APP_SIGN_STORE_PATH="$SIGN_DIR/OpenHarmony.p12"
export APP_SIGN_KEY_ALIAS="openharmony application release"
export APP_SIGN_KEY_PASSWORD="$PUBLIC_TEST_PASSWORD"
export APP_SIGN_STORE_PASSWORD="$PUBLIC_TEST_PASSWORD"
chmod 600 "$SIGN_DIR"/*
echo "CI-only OpenHarmony test signing profile prepared for $BUNDLE_NAME"
