#!/usr/bin/env node
// Configure hvigor signingConfigs with partner Developer ID material so hvigor performs
// SignHap + SignApp (whole-package signing), matching hmapp guide.
// Replicates hvigor-ohos-plugin DecipherUtil exactly (pbkdf2 password = xorBuffer.toString()).
import { createCipheriv, pbkdf2Sync, randomBytes } from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';

const [workspace] = process.argv.slice(2);
if (!workspace) { console.error('usage: node prepare_partner_hvigor_signing.mjs <workspace>'); process.exit(2); }
const sign = path.join(workspace, 'ci/signing');
const material = path.join(sign, 'material');
const COMPONENT = Buffer.from([49, 243, 9, 115, 214, 175, 91, 184, 211, 190, 177, 88, 101, 131, 192, 119]);

function xor(...arrays) {
  const out = Buffer.alloc(arrays[0].length);
  for (let i = 0; i < out.length; i++) { let v = 0; for (const a of arrays) v ^= a[i]; out[i] = v; }
  return out;
}
function encrypt(key, plaintext) {
  const iv = randomBytes(12);
  const c = createCipheriv('aes-128-gcm', key, iv);
  const payload = Buffer.concat([c.update(plaintext), c.final(), c.getAuthTag()]);
  const out = Buffer.alloc(4 + 12 + payload.length);
  out.writeUInt32BE(payload.length, 0); iv.copy(out, 4); payload.copy(out, 16);
  return out;
}
function writeOne(dir, data) {
  fs.mkdirSync(dir, { recursive: true, mode: 0o700 });
  fs.writeFileSync(path.join(dir, randomBytes(16).toString('hex')), data, { mode: 0o600 });
}

// fresh material (hvigor-compatible)
fs.rmSync(material, { recursive: true, force: true });
const salt = randomBytes(16);
const parts = [randomBytes(16), randomBytes(16), randomBytes(16)];
const dataKey = randomBytes(16);
const rootKey = pbkdf2Sync(xor(...parts, COMPONENT).toString(), salt, 10000, 16, 'sha256');
writeOne(path.join(material, 'ac'), salt);
writeOne(path.join(material, 'ce'), encrypt(rootKey, dataKey));
parts.forEach((p, i) => writeOne(path.join(material, 'fd', String(i)), p));

const pwd = process.env.APP_SIGN_KEY_PASSWORD || 'localinference123';
const alias = process.env.APP_SIGN_KEY_ALIAS || 'hmoslocalinference';
const enc = encrypt(dataKey, Buffer.from(pwd, 'utf8')).toString('hex');

const profile = {
  app: {
    signingConfigs: [{
      name: 'default',
      type: 'HarmonyOS',
      material: {
        certpath: process.env.APP_SIGN_CERT_PATH || path.join(sign, 'hmoslocalinference.cer'),
        keyAlias: alias,
        keyPassword: enc,
        profile: process.env.APP_SIGN_PROFILE_PATH || path.join(sign, 'hmoslocalinferenceRelease.p7b'),
        signAlg: 'SHA256withECDSA',
        storeFile: process.env.APP_SIGN_STORE_PATH || path.join(sign, 'hmoslocalinference.p12'),
        storePassword: enc,
      },
    }],
    products: [{
      name: 'default',
      targetSdkVersion: '6.1.0(23)',
      compatibleSdkVersion: '6.1.0(23)',
      runtimeOS: 'HarmonyOS',
      buildOption: {
        strictMode: { caseSensitiveCheck: true, useNormalizedOHMUrl: true },
        packOptions: { appWithSignedPkg: true },
      },
      signingConfig: 'default',
    }],
    buildModeSet: [{ name: 'debug' }, { name: 'release' }],
  },
  modules: [{ name: 'entry', srcPath: './entry', targets: [{ name: 'default', applyToProducts: ['default'] }] }],
};
fs.writeFileSync(path.join(workspace, 'examples/app/modelstack/build-profile.json5'), JSON.stringify(profile, null, 2) + '\n');
console.log('hvigor signingConfigs configured (hvigor-compatible material, whole-package signing)');
