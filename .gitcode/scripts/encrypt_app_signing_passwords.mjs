#!/usr/bin/env node
// DevEco-compatible signing-password encryption for CI-only build profiles.
import { createCipheriv, pbkdf2Sync, randomBytes } from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';

const [storeFile, keyPassword, storePassword, outputFile] = process.argv.slice(2);
if (!storeFile || keyPassword === undefined || storePassword === undefined || !outputFile) {
  console.error('Usage: node encrypt_app_signing_passwords.mjs <p12> <keyPassword> <storePassword> <output.json>');
  process.exit(2);
}

const ITERATIONS = 10000;
const KEY_LEN = 16;
const IV_LEN = 12;
const TAG_LEN = 16;
const PREFIX = Buffer.from([49, 243, 9, 115, 214, 175, 91, 184, 211, 190, 177, 88, 101, 131, 192, 119]);

function xor(...arrays) {
  const out = Buffer.alloc(arrays[0].length);
  for (let i = 0; i < out.length; i++) {
    let value = 0;
    for (const array of arrays) value ^= array[i];
    out[i] = value;
  }
  return out;
}

function deriveKey(parts, salt) {
  return pbkdf2Sync(xor(...parts, PREFIX), salt, ITERATIONS, KEY_LEN, 'sha256');
}

function encrypt(key, plaintext) {
  const iv = randomBytes(IV_LEN);
  const cipher = createCipheriv('aes-128-gcm', key, iv);
  const encrypted = Buffer.concat([cipher.update(plaintext), cipher.final()]);
  const payload = Buffer.concat([encrypted, cipher.getAuthTag()]);
  const result = Buffer.alloc(4 + IV_LEN + payload.length);
  result.writeUInt32BE(payload.length, 0);
  iv.copy(result, 4);
  payload.copy(result, 4 + IV_LEN);
  return result;
}

function writeRandomFile(directory, data) {
  fs.mkdirSync(directory, { recursive: true, mode: 0o700 });
  const file = path.join(directory, randomBytes(KEY_LEN).toString('hex'));
  fs.writeFileSync(file, data, { mode: 0o600 });
}

const material = path.join(path.dirname(path.resolve(storeFile)), 'material');
fs.rmSync(material, { recursive: true, force: true });
const salt = randomBytes(KEY_LEN);
const parts = [randomBytes(KEY_LEN), randomBytes(KEY_LEN), randomBytes(KEY_LEN)];
const dataKey = randomBytes(KEY_LEN);
const wrappingKey = deriveKey(parts, salt);
writeRandomFile(path.join(material, 'ac'), salt);
writeRandomFile(path.join(material, 'ce'), encrypt(wrappingKey, dataKey));
parts.forEach((part, index) => writeRandomFile(path.join(material, 'fd', String(index)), part));

const keyEncrypted = encrypt(dataKey, Buffer.from(keyPassword, 'utf8')).toString('hex');
const storeEncrypted = keyPassword === storePassword
  ? keyEncrypted
  : encrypt(dataKey, Buffer.from(storePassword, 'utf8')).toString('hex');
fs.writeFileSync(outputFile, JSON.stringify({
  keyPassword: keyEncrypted,
  storePassword: storeEncrypted,
}) + '\n', { mode: 0o600 });
console.log(`Encrypted signing passwords and created ${material}`);
