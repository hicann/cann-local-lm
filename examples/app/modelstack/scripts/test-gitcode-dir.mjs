#!/usr/bin/env node
/*
 * GitCode 目录增量下载：URL 解析、MANIFEST 解析、LFS batch 解析、增量规划、配置映射（纯逻辑 host 测试）
 * 运行：node scripts/test-gitcode-dir.mjs
 */
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import * as nodeModule from 'node:module';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const { stripTypeScriptTypes } = nodeModule;
if (typeof stripTypeScriptTypes !== 'function') {
  console.error(`Error: requires Node.js >= 22.6.0, current ${process.version}.`);
  process.exit(1);
}

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const source = readFileSync(join(root, 'entry/src/main/ets/model/GitCodeDir.ets'), 'utf8');
const js = stripTypeScriptTypes(source, { mode: 'strip' });
const mod = await import(`data:text/javascript;base64,${Buffer.from(js).toString('base64')}`);
const {
  GITCODE_QWEN4_DIR_URL, GITCODE_MANIFEST_NAME, GITCODE_LFS_TTL_SECONDS, GITCODE_TREE_API_BASE,
  parseGitCodeDirUrl, isSha256Hex, isSafeRelPath, parseManifestSha256,
  gitCodeRawFileUrl, gitCodeBlobRawUrl, gitCodeLfsBatchUrl, gitCodeLfsBatchBody,
  parseGitCodeLfsBatch, planGitCodeIncremental, gitCodeDirVersion, gitCodeDirUrlForModel,
  gitCodeDirVersionNamesForModel, gitCodeDirVariantsForModel, gitCodeVersionedId,
  gitCodeTreeApiUrl, parseGitCodeTreePage, manifestFromTreeItems, treeStatsFromItems,
  isChecksumManifestItem, checksumManifestCandidates
} = mod;

const sha = (c) => (String(c).repeat(64)).slice(0, 64);

let passed = 0;
let failed = 0;
function test(name, fn) {
  try {
    fn();
    passed++;
    console.log(`  PASS  ${name}`);
  } catch (err) {
    failed++;
    console.error(`  FAIL  ${name}`);
    console.error(`        ${String(err.message).split('\n')[0]}`);
  }
}

console.log('GitCodeDir tests');

test('G-01 目录 URL 解析：owner/repo/branch/dir 与多级目录', () => {
  assert.equal(GITCODE_MANIFEST_NAME, 'MANIFEST.sha256');
  assert.equal(GITCODE_LFS_TTL_SECONDS, 600);
  const ref = parseGitCodeDirUrl(GITCODE_QWEN4_DIR_URL);
  assert.deepEqual(ref, {
    owner: 'openharmony-models',
    repo: 'Qwen4-35B-A3B',
    branch: 'master',
    dir: 'Qwen4-35B-A3B-X90-MegaKernel-20261229-1920'
  });
  assert.equal(gitCodeDirVersion(ref), 'Qwen4-35B-A3B-X90-MegaKernel-20261229-1920');
  const nested = parseGitCodeDirUrl('https://gitcode.com/o/r/tree/dev/a/b/c/?x=1#top');
  assert.equal(nested.dir, 'a/b/c');
  assert.equal(gitCodeDirVersion(nested), 'c');
});

test('G-02 非 tree / 非 gitcode / 缺目录段的 URL 返回 null', () => {
  assert.equal(parseGitCodeDirUrl('https://gitcode.com/o/r/blob/master/model.zip'), null);
  assert.equal(parseGitCodeDirUrl('https://github.com/o/r/tree/master/dir'), null);
  assert.equal(parseGitCodeDirUrl('https://gitcode.com/o/r/tree/master'), null);
  assert.equal(parseGitCodeDirUrl(''), null);
  assert.equal(parseGitCodeDirUrl('https://gitcode.com/o/r'), null);
});

test('G-03 sha256 与相对路径安全校验', () => {
  assert.equal(isSha256Hex(sha('a')), true);
  assert.equal(isSha256Hex(sha('A')), true);
  assert.equal(isSha256Hex('abc'), false);
  assert.equal(isSha256Hex(sha('z')), false);
  assert.equal(isSafeRelPath('weight/SubGraph_abc.weight'), true);
  assert.equal(isSafeRelPath('config.json'), true);
  assert.equal(isSafeRelPath('/etc/passwd'), false);
  assert.equal(isSafeRelPath('../etc/passwd'), false);
  assert.equal(isSafeRelPath('a/../b'), false);
  assert.equal(isSafeRelPath('a\\b'), false);
  assert.equal(isSafeRelPath(''), false);
});

test('G-04 parseManifestSha256：标准格式、去注释、跳过非法行与重复路径', () => {
  const s1 = sha('1');
  const s2 = sha('2');
  const text = [
    '# comment',
    '',
    `${s1}  api_config.json`,
    `${s2}  weight/SubGraph_1.weight`,
    'badline',
    `${s1}  ../escape.bin`,
    `${s1}  /abs.bin`,
    `${s2}  api_config.json`, // 重复路径跳过
    `${s1.toUpperCase()}  tokenizer.json` // 大写 sha 归一化为小写
  ].join('\n');
  const entries = parseManifestSha256(text);
  assert.equal(entries.length, 3);
  assert.deepEqual(entries[0], { sha256: s1, relPath: 'api_config.json' });
  assert.deepEqual(entries[1], { sha256: s2, relPath: 'weight/SubGraph_1.weight' });
  assert.deepEqual(entries[2], { sha256: s1, relPath: 'tokenizer.json' });
});

test('G-05 raw / batch URL 与请求体构造', () => {
  const ref = parseGitCodeDirUrl(GITCODE_QWEN4_DIR_URL);
  assert.equal(gitCodeRawFileUrl(ref, 'config.json'),
    'https://raw.gitcode.com/openharmony-models/Qwen4-35B-A3B/raw/master/Qwen4-35B-A3B-X90-MegaKernel-20261229-1920/config.json');
  assert.equal(gitCodeLfsBatchUrl(ref),
    'https://gitcode.com/openharmony-models/Qwen4-35B-A3B.git/info/lfs/objects/batch');
  const body = JSON.parse(gitCodeLfsBatchBody([{ sha256: sha('a'), relPath: 'x.bin' }]));
  assert.equal(body.operation, 'download');
  assert.deepEqual(body.transfers, ['basic']);
  assert.deepEqual(body.objects, [{ oid: sha('a') }]);
});

test('G-06 parseGitCodeLfsBatch：仅收有 href 且无 error 的对象，解析 size', () => {
  const oidLfs = sha('a');
  const oidRaw = sha('b');
  const resp = JSON.stringify({
    transfer: 'basic',
    objects: [
      { oid: oidLfs, size: 20480458752, actions: { download: { href: 'https://cdn.example/lfs', expires_in: 600 } } },
      { oid: oidRaw, size: 53593, actions: { download: { href: '' } }, error: { code: 404, message: 'not lfs' } },
      { oid: 'bad', size: 1, actions: { download: { href: 'https://cdn.example/bad' } } }
    ]
  });
  const got = parseGitCodeLfsBatch(resp);
  assert.equal(got.size, 1);
  assert.deepEqual(got.get(oidLfs), { href: 'https://cdn.example/lfs', size: 20480458752 });
  assert.equal(got.has(oidRaw), false);
});

test('G-07 planGitCodeIncremental：本地一致跳过、变化/缺失下载、LFS 与 raw 分流', () => {
  const ref = parseGitCodeDirUrl(GITCODE_QWEN4_DIR_URL);
  const sLfs = sha('a');
  const sRaw = sha('b');
  const sChanged = sha('c');
  const manifest = [
    { sha256: sLfs, relPath: 'ple_fp8.bin' },
    { sha256: sRaw, relPath: 'config.json' },
    { sha256: sChanged, relPath: 'weight/weight_0.weight' }
  ];
  const local = new Map([
    ['ple_fp8.bin', sLfs],                  // 一致 → 跳过
    ['config.json', sha('d')],              // 变化 → 下载（raw）
    ['weight/weight_0.weight', sha('e')]    // 变化 → 下载（LFS）
  ]);
  const lfs = new Map([
    [sLfs, { href: 'https://cdn.example/a', size: 20480458752 }],
    [sChanged, { href: 'https://cdn.example/c', size: 999 }]
  ]);
  const plan = planGitCodeIncremental(manifest, local, lfs, ref);
  assert.equal(plan.length, 3);
  assert.equal(plan[0].action, 'skip');
  assert.equal(plan[0].url, '');
  assert.equal(plan[1].action, 'download');
  assert.equal(plan[1].lfs, false);
  assert.equal(plan[1].url, gitCodeRawFileUrl(ref, 'config.json'));
  assert.equal(plan[1].size, 0);
  assert.equal(plan[2].action, 'download');
  assert.equal(plan[2].lfs, true);
  assert.equal(plan[2].url, 'https://cdn.example/c');
  assert.equal(plan[2].size, 999);
  // 增量：只有 1 个变化文件命中下载
  assert.equal(plan.filter((p) => p.action === 'download').length, 2);
});

test('G-08 配置映射：Qwen4 命中目录通道，其它模型返回空串', () => {
  const variants = gitCodeDirVariantsForModel('Qwen4-35B-A3B');
  assert.equal(gitCodeDirUrlForModel('Qwen4-35B-A3B'), variants[0].dirUrl);
  assert.ok(variants.some((v) => v.dirVersion === 'Qwen4-35B-A3B'));
  assert.equal(gitCodeDirUrlForModel('MiniCPM5-1B'), '');
  assert.equal(gitCodeDirUrlForModel(''), '');
});

test('G-09 真实 MANIFEST 与 batch 快照：36 文件、17 LFS（12 唯一 OID）、增量只下 1 个', () => {
  const manifestText = readFileSync(join(root, 'scripts/fixtures/gitcode-qwen4-manifest.sha256'), 'utf8');
  const entries = parseManifestSha256(manifestText);
  assert.equal(entries.length, 36);
  const lfs = parseGitCodeLfsBatch(readFileSync(join(root, 'scripts/fixtures/gitcode-qwen4-lfs.json'), 'utf8'));
  // 17 个 LFS 文件中有 6 个 SubGraph 共享同一 sha256，去重后 12 个唯一 OID
  assert.equal(lfs.size, 12);
  const ref = parseGitCodeDirUrl(GITCODE_QWEN4_DIR_URL);
  const local = new Map(entries.map((e) => [e.relPath, e.sha256]));
  local.set('ple_fp8.bin', sha('0')); // 仅主权重变化
  const plan = planGitCodeIncremental(entries, local, lfs, ref);
  const toDownload = plan.filter((p) => p.action === 'download');
  assert.equal(toDownload.length, 1);
  assert.equal(toDownload[0].entry.relPath, 'ple_fp8.bin');
  assert.equal(toDownload[0].lfs, true);
  assert.equal(toDownload[0].size, 20480458752);
});

test('G-10 gitCodeTreeApiUrl：项目名 URL 编码、子目录与分页参数', () => {
  const ref = parseGitCodeDirUrl(GITCODE_QWEN4_DIR_URL);
  assert.equal(GITCODE_TREE_API_BASE, 'https://web-api.gitcode.com/api/v2/projects');
  assert.equal(
    gitCodeTreeApiUrl(ref, '', 1),
    'https://web-api.gitcode.com/api/v2/projects/openharmony-models%2FQwen4-35B-A3B/repository/logs_tree?per_page=100&ref=master&path=Qwen4-35B-A3B-X90-MegaKernel-20261229-1920&page=1&__s=aihub'
  );
  assert.equal(
    gitCodeTreeApiUrl(ref, 'weight', 2),
    'https://web-api.gitcode.com/api/v2/projects/openharmony-models%2FQwen4-35B-A3B/repository/logs_tree?per_page=100&ref=master&path=Qwen4-35B-A3B-X90-MegaKernel-20261229-1920%2Fweight&page=2&__s=aihub'
  );
});

test('G-11 parseGitCodeTreePage：size 字符串/数字兼容、非法行跳过、格式错误返回 null', () => {
  const page = parseGitCodeTreePage(JSON.stringify({
    page_num: 1, page_size: 100, total: 3, page_count: 1,
    content: [
      { name: 'weight', path: 'dir/weight', category: 'dir', size: '8', md5: '', lfs_oid_sha256: '', blob_id: 'b0' },
      { name: 'config.json', path: 'dir/config.json', category: 'file', size: 53593, md5: 'abc', lfs_oid_sha256: '', blob_id: 'b1' },
      { name: 'ple_fp8.bin', path: 'dir/ple_fp8.bin', category: 'lfs', size: '20480458752', md5: 'def', lfs_oid_sha256: sha('a'), blob_id: 'b2' },
      { name: '', path: 'dir/bad', category: 'file', size: '1', md5: '', lfs_oid_sha256: '', blob_id: 'b3' }
    ]
  }));
  assert.notEqual(page, null);
  assert.equal(page.pageCount, 1);
  assert.equal(page.content.length, 3);
  assert.deepEqual(page.content[0], { name: 'weight', path: 'dir/weight', category: 'dir', size: 8, md5: '', lfsOidSha256: '', blobId: 'b0' });
  assert.equal(page.content[1].size, 53593);
  assert.equal(page.content[1].lfsOidSha256, '');
  assert.equal(page.content[1].blobId, 'b1');
  assert.equal(page.content[2].size, 20480458752);
  assert.equal(page.content[2].lfsOidSha256, sha('a'));
  assert.equal(parseGitCodeTreePage('not-json'), null);
  assert.equal(parseGitCodeTreePage('{}'), null);
});

test('G-12 真实目录树快照：36 文件、16 LFS、准确字节数，与 MANIFEST 完全一致', () => {
  const rawItems = JSON.parse(readFileSync(join(root, 'scripts/fixtures/gitcode-qwen4-tree.json'), 'utf8'));
  const treePage = parseGitCodeTreePage(JSON.stringify({
    page_num: 1, page_size: 100, total: rawItems.length, page_count: 1, content: rawItems
  }));
  const items = treePage.content;
  const ref = parseGitCodeDirUrl(GITCODE_QWEN4_DIR_URL);
  const fromTree = manifestFromTreeItems(items, ref);
  const stats = treeStatsFromItems(items, ref);
  assert.equal(fromTree.length, 36); // tree 37 个文件减去 MANIFEST.sha256 自身
  assert.equal(stats.sizeByPath.size, 37);
  assert.equal(stats.sizeByPath.get('MANIFEST.sha256'), 3543);
  assert.equal(fromTree.filter((e) => e.sha256.length > 0).length, 16);
  assert.equal(new Set(fromTree.filter((e) => e.sha256.length > 0).map((e) => e.sha256)).size, 11);
  assert.equal(stats.sizeByPath.get('ple_fp8.bin'), 20480458752);
  assert.equal(stats.sizeByPath.get('weight/weight_0.weight'), 16186298368);
  assert.equal(fromTree.find((e) => e.relPath === 'MANIFEST.sha256'), undefined); // 清单文件自身不下载
  const manifest = parseManifestSha256(readFileSync(join(root, 'scripts/fixtures/gitcode-qwen4-manifest.sha256'), 'utf8'));
  assert.equal(manifest.length, fromTree.length);
  for (const entry of fromTree) {
    if (entry.sha256.length > 0) {
      const expected = manifest.find((m) => m.relPath === entry.relPath);
      assert.equal(entry.sha256, expected.sha256, entry.relPath);
    }
  }
  // batch 快照里的 size 为 0，规划仍能从 treeStats 拿到准确大小
  const lfs = parseGitCodeLfsBatch(readFileSync(join(root, 'scripts/fixtures/gitcode-qwen4-lfs.json'), 'utf8'));
  const merged = manifest.map((m) => ({ sha256: m.sha256, relPath: m.relPath }));
  const plan = planGitCodeIncremental(merged, new Map(), lfs, ref, stats);
  assert.equal(plan.length, 36);
  assert.equal(plan.filter((p) => p.action === 'download').length, 36);
  assert.equal(plan.reduce((sum, p) => sum + p.size, 0), 41092476459);
  assert.equal(plan.find((p) => p.entry.relPath === 'config.json').size, 53593);
  assert.equal(plan.find((p) => p.entry.relPath === 'ple_fp8.bin').size, 20480458752);
});

test('G-13 gitCodeLfsBatchBody：跳过空/非法 OID 并去重', () => {
  const body = JSON.parse(gitCodeLfsBatchBody([
    { sha256: '', relPath: 'config.json' },
    { sha256: sha('a'), relPath: 'a.bin' },
    { sha256: sha('a'), relPath: 'a_dup.bin' },
    { sha256: 'bad', relPath: 'b.bin' },
    { sha256: sha('c'), relPath: 'c.bin' }
  ]));
  assert.deepEqual(body.objects, [{ oid: sha('a') }, { oid: sha('c') }]);
});

test('G-14 blob raw 通道：普通文件（含 .omc）走 web-api blob raw，避开 raw.gitcode.com 403', () => {
  const ref = parseGitCodeDirUrl(GITCODE_QWEN4_DIR_URL);
  const blob = '70ca165f7c375f7885342a132bc6da232a72cce4';
  assert.equal(
    gitCodeBlobRawUrl(ref, blob, 'draft_prefill.omc'),
    'https://web-api.gitcode.com/api/v2/projects/openharmony-models%2FQwen4-35B-A3B/repository/blobs/70ca165f7c375f7885342a132bc6da232a72cce4/raw?file_name=draft_prefill.omc'
  );
  const rawItems = JSON.parse(readFileSync(join(root, 'scripts/fixtures/gitcode-qwen4-tree.json'), 'utf8'));
  const treePage = parseGitCodeTreePage(JSON.stringify({ page_num: 1, page_size: 100, total: rawItems.length, page_count: 1, content: rawItems }));
  const stats = treeStatsFromItems(treePage.content, ref);
  const manifest = parseManifestSha256(readFileSync(join(root, 'scripts/fixtures/gitcode-qwen4-manifest.sha256'), 'utf8'));
  const lfs = parseGitCodeLfsBatch(readFileSync(join(root, 'scripts/fixtures/gitcode-qwen4-lfs.json'), 'utf8'));
  const plan = planGitCodeIncremental(manifest, new Map(), lfs, ref, stats);
  // 19 个非 LFS 文件全部带 blobId，走 web-api blob raw；17 个 LFS 走 CDN
  const nonLfs = plan.filter((p) => !p.lfs);
  assert.equal(nonLfs.length, 19);
  assert.equal(nonLfs.filter((p) => p.url.startsWith('https://web-api.gitcode.com/api/v2/projects/') && p.url.includes('/repository/blobs/')).length, 19);
  assert.equal(nonLfs.filter((p) => p.url.includes('raw.gitcode.com')).length, 0);
  const omc = nonLfs.find((p) => p.entry.relPath === 'draft_prefill.omc');
  assert.equal(omc.url, gitCodeBlobRawUrl(ref, blob, 'draft_prefill.omc'));
  assert.equal(omc.size, 301753);
  // 无 treeStats 时回退旧 raw 通道（向后兼容）
  const legacy = planGitCodeIncremental(manifest, new Map(), lfs, ref);
  assert.equal(legacy.find((p) => p.entry.relPath === 'config.json').url, gitCodeRawFileUrl(ref, 'config.json'));
});

test('G-15 下载校验规则：SHA-256 校验启用，无权威哈希时按准确字节数校验', () => {
  const client = readFileSync(join(root, 'entry/src/main/ets/service/GitCodeDirClient.ets'), 'utf8');
  const active = client.split('\n')
    .filter((line) => !line.trim().startsWith('//') && !line.trim().startsWith('*'))
    .join('\n');
  assert.ok(!client.includes('【临时排查】'), '不得残留临时排查注释');
  assert.ok(!client.includes('【临时注释】'), '不得残留临时注释');
  assert.ok(active.includes('const expectedSha: string = isSha256Hex(item.entry.sha256)'));
  assert.ok(active.includes('await gitCodeFileSha256(targetPath)'));
  assert.ok(active.includes('const maxAttempts: number = 3'));
  assert.ok(active.includes('SHA-256 不匹配'));
  assert.ok(active.includes('大小不匹配'));
  const catalog = readFileSync(join(root, 'entry/src/main/ets/service/ErrorCatalog.ets'), 'utf8');
  assert.ok(catalog.includes("'文件校验失败'"), '校验失败须映射为模型安装包校验失败');
  // 仅合法 64 位十六进制哈希启用 SHA-256 校验，空串/非法值走大小校验
  assert.equal(isSha256Hex(sha('a')), true);
  assert.equal(isSha256Hex(''), false);
  assert.equal(isSha256Hex('bad'), false);
});

test('G-16 版本拍平：Qwen4 两个版本各自成行，版本化 id 唯一', () => {
  const versions = gitCodeDirVersionNamesForModel('Qwen4-35B-A3B');
  assert.equal(versions.length, 2);
  assert.equal(versions[0], 'Qwen4-35B-A3B-X90-EdgeMoE-v0.2.0-HighPerf-LowMem-20261231');
  assert.equal(versions[1], 'Qwen4-35B-A3B');
  assert.deepEqual(gitCodeDirVersionNamesForModel('MiniCPM5-1B'), []);
  const variants = gitCodeDirVariantsForModel('Qwen4-35B-A3B');
  assert.equal(variants.length, 2);
  for (const v of variants) {
    const ref = parseGitCodeDirUrl(v.dirUrl);
    assert.notEqual(ref, null);
    assert.equal(gitCodeDirVersion(ref), v.dirVersion);
  }
  assert.deepEqual(gitCodeDirVariantsForModel('MiniCPM5-1B'), []);
  assert.equal(gitCodeDirUrlForModel('Qwen4-35B-A3B'), variants[0].dirUrl);
  // 同一社区 id 的两个版本生成不同版本化 id，且稳定
  const baseId = '6b28f4604c68e63de5493efd';
  const idA = gitCodeVersionedId(baseId, versions[0]);
  const idB = gitCodeVersionedId(baseId, versions[1]);
  assert.notEqual(idA, idB);
  assert.equal(idA, gitCodeVersionedId(baseId, versions[0]));
  assert.ok(idA.includes(baseId) && idA.includes(versions[0]));
});

test('G-17 清单格式解析：多种清单命名共享同一 <sha256>  <path> 格式', () => {
  const sample = '2bd3d670055f96b3b37cf12dc6c97b442ffe5cd4ebf8b6f8eaa422dd74056278  cmd_gm.bin\n' +
    '14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba  config.json\n';
  const parsed = parseManifestSha256(sample);
  assert.equal(parsed.length, 2);
  assert.equal(parsed[0].relPath, 'cmd_gm.bin');
  assert.equal(parsed[1].sha256, '14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba');
});

test('G-18 清单动态发现：从目录树按命名特征识别，不硬编码文件名', () => {
  const dir = 'Qwen4-35B-A3B-X90-MegaKernel-20261229-1920';
  const ref = parseGitCodeDirUrl(`https://gitcode.com/openharmony-models/Qwen4-35B-A3B/tree/master/${dir}`);
  const item = (name, category = 'file', size = 3543, blobId = 'abc123') => ({
    name: name, path: `${dir}/${name}`, category: category, size: size,
    md5: '', lfsOidSha256: '', blobId: blobId
  });
  // 根目录普通小文件，含 sha256/checksum/manifest 关键词的均被识别
  const candidates = checksumManifestCandidates([
    item('config.json', 'file', 53593),
    item('ple_fp8.bin', 'lfs', 20480458752),
    item('MANIFEST.sha256', 'file', 3543),
    item('SHA256SUMS.txt', 'file', 2494),
    item('checksums.sha256', 'file', 4096),
    item('dec70_ar_s1.omc.sha256', 'file', 84),     // 单产物校验不算
    item('v0.2.0_manifest.json', 'file', 512),      // JSON 元数据不算
    item('weights.sha256', 'lfs', 1024),           // LFS 不算
    item('sub/MANIFEST.sha256', 'file', 100),       // 子目录不算
    item('huge_manifest.txt', 'file', 9 * 1024 * 1024) // 超大文件不算
  ], ref);
  const names = candidates.map((c) => c.name);
  assert.ok(names.includes('MANIFEST.sha256'));
  assert.ok(names.includes('SHA256SUMS.txt'));
  assert.ok(names.includes('checksums.sha256'));
  assert.equal(names.length, 3);
  // 含 sha256 的优先，同档按体积升序（SHA256SUMS.txt 2494 < MANIFEST.sha256 3543 < checksums.sha256 4096）
  assert.deepEqual(names, ['SHA256SUMS.txt', 'MANIFEST.sha256', 'checksums.sha256']);
  assert.equal(isChecksumManifestItem(item('config.json'), ref), false);
  assert.equal(isChecksumManifestItem(item('MANIFEST.sha256', 'lfs'), ref), false);

  // 清单文件自身不进入待下载清单
  const fromTree = manifestFromTreeItems([
    item('config.json', 'file', 53593),
    item('MANIFEST.sha256', 'file', 3543),
    item('SHA256SUMS.txt', 'file', 2494)
  ], ref);
  assert.deepEqual(fromTree.map((e) => e.relPath), ['config.json']);
});

test('G-19 真实目录树快照可动态发现清单', () => {
  const raw = JSON.parse(readFileSync(join(root, 'scripts/fixtures/gitcode-qwen4-tree.json'), 'utf8'));
  const page = parseGitCodeTreePage(JSON.stringify({ page_num: 1, page_size: 100, total: raw.length, page_count: 1, content: raw }));
  const items = page.content;
  const ref = parseGitCodeDirUrl(GITCODE_QWEN4_DIR_URL);
  const candidates = checksumManifestCandidates(items, ref);
  assert.equal(candidates.length, 1);
  assert.equal(candidates[0].name, GITCODE_MANIFEST_NAME);
  assert.ok(candidates[0].blobId.length > 0, '清单应带 blobId 以便走 blob raw');
  const client = readFileSync(join(root, 'entry/src/main/ets/service/GitCodeDirClient.ets'), 'utf8');
  assert.ok(client.includes('checksumManifestCandidates('), '客户端须用动态发现而非硬编码文件名');
  assert.ok(client.includes('gitCodeBlobRawUrl(ref, item.blobId, item.name)'), '清单优先走 blob raw 避开 raw 403');
});

test('G-20 暂停后继续保留 staging 与分片断点，进度按落盘字节续接', () => {
  const manager = readFileSync(join(root, 'entry/src/main/ets/service/DownloadManager.ets'), 'utf8');
  const client = readFileSync(join(root, 'entry/src/main/ets/service/GitCodeDirClient.ets'), 'utf8');
  assert.ok(manager.includes('stagingReady: boolean;'), 'InstallContext 需记录 staging 初始化状态');
  assert.ok(manager.includes('if (!ctx.stagingReady) {'), 'runDirTask 仅在首次进入时清理并创建 staging');
  assert.ok(manager.includes('ctx.stagingReady = true;'), '首次初始化后需标记 staging 已就绪');
  assert.ok(client.includes('if (attempt > 0) {'), 'downloadOne 首次尝试不得清空断点');
  assert.ok(client.includes('private onDiskBytes(item: DirPlanItem, targetPath: string): number'),
    'execute 需按 staging 已落盘字节初始化进度基线');
  assert.ok(client.includes('onBytes: (absBytes: number) => void'),
    '分片/流式下载上报文件绝对字节，重下时自动扣回重复计数');
});

console.log(`\nGitCodeDir tests: ${passed} passed, ${failed} failed`);
process.exit(failed > 0 ? 1 : 0);
