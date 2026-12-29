/**
 * Zero-dependency browser ZIP reader for SceneDex portable `.zip` map bundles.
 *
 * Supports STORE (method 0) and DEFLATE (method 8 via native DecompressionStream),
 * UTF-8 filenames, ZIP64 end-of-central-directory records, and automatic stripping
 * of a single common wrapper folder.
 */

const SIG_LOCAL_FILE = 0x04034b50;
const SIG_CENTRAL_DIR = 0x02014b50;
const SIG_EOCD = 0x06054b50;
const SIG_ZIP64_EOCD = 0x06064b50;
const SIG_ZIP64_LOC = 0x07064b50;

const _utf8Decoder = new TextDecoder('utf-8');

export function guessMimeType(path) {
  const lower = String(path || '').toLowerCase();
  if (lower.endsWith('.glb')) return 'model/gltf-binary';
  if (lower.endsWith('.gltf')) return 'model/gltf+json';
  if (lower.endsWith('.json')) return 'application/json; charset=utf-8';
  if (lower.endsWith('.mp4') || lower.endsWith('.m4v')) return 'video/mp4';
  if (lower.endsWith('.webm')) return 'video/webm';
  if (lower.endsWith('.mov')) return 'video/quicktime';
  if (lower.endsWith('.jpg') || lower.endsWith('.jpeg')) return 'image/jpeg';
  if (lower.endsWith('.png')) return 'image/png';
  if (lower.endsWith('.webp')) return 'image/webp';
  return 'application/octet-stream';
}

function readUint64AsNumber(view, offset) {
  const lo = view.getUint32(offset, true);
  const hi = view.getUint32(offset + 4, true);
  return hi * 4294967296 + lo;
}

function findEocdOffset(view, byteLength) {
  const minOffset = Math.max(0, byteLength - 65557);
  for (let off = byteLength - 22; off >= minOffset; off--) {
    if (view.getUint32(off, true) === SIG_EOCD) {
      const commentLen = view.getUint16(off + 20, true);
      if (off + 22 + commentLen === byteLength) {
        return off;
      }
    }
  }
  throw new Error('不是有效的 ZIP 压缩包（未找到中央目录）');
}

function parseZip64Extra(view, extraOffset, extraLen, needUncomp, needComp, needLocalOff) {
  const out = {};
  let pos = extraOffset;
  const end = extraOffset + extraLen;
  while (pos + 4 <= end) {
    const headerId = view.getUint16(pos, true);
    const dataSize = view.getUint16(pos + 2, true);
    pos += 4;
    if (headerId === 0x0001) {
      let cur = pos;
      if (needUncomp && cur + 8 <= pos + dataSize) {
        out.uncompSize = readUint64AsNumber(view, cur);
        cur += 8;
      }
      if (needComp && cur + 8 <= pos + dataSize) {
        out.compSize = readUint64AsNumber(view, cur);
        cur += 8;
      }
      if (needLocalOff && cur + 8 <= pos + dataSize) {
        out.localOffset = readUint64AsNumber(view, cur);
      }
      break;
    }
    pos += dataSize;
  }
  return out;
}

async function inflateRawBytes(compBytes) {
  if (typeof DecompressionStream === 'undefined') {
    throw new Error('当前浏览器不支持原生 ZIP 解压（DecompressionStream），请升级至新版 Chrome / Safari / Edge / Firefox');
  }
  const ds = new DecompressionStream('deflate-raw');
  const stream = new Blob([compBytes]).stream().pipeThrough(ds);
  const ab = await new Response(stream).arrayBuffer();
  return new Uint8Array(ab);
}

/**
 * Parse a ZIP ArrayBuffer into a normalized Map<string, ZipEntry>.
 *
 * Each ZipEntry exposes:
 *   - path: string (normalized forward-slash path with common wrapper dir stripped)
 *   - size: number (uncompressed bytes)
 *   - readBytes(): Promise<Uint8Array>
 *   - readText(): Promise<string>
 *   - toBlobUrl(mime?): Promise<string>
 */
export async function parseZipArrayBuffer(arrayBuffer) {
  const bytes = new Uint8Array(arrayBuffer);
  const view = new DataView(arrayBuffer);
  const eocdOff = findEocdOffset(view, bytes.byteLength);

  let entryCount = view.getUint16(eocdOff + 10, true);
  let cdOffset = view.getUint32(eocdOff + 16, true);

  // Handle ZIP64 EOCD when count/offset hits 0xFFFF / 0xFFFFFFFF
  if ((entryCount === 0xffff || cdOffset === 0xffffffff) && eocdOff >= 20) {
    const locOff = eocdOff - 20;
    if (view.getUint32(locOff, true) === SIG_ZIP64_LOC) {
      const z64Off = readUint64AsNumber(view, locOff + 8);
      if (z64Off + 56 <= bytes.byteLength && view.getUint32(z64Off, true) === SIG_ZIP64_EOCD) {
        entryCount = readUint64AsNumber(view, z64Off + 32);
        cdOffset = readUint64AsNumber(view, z64Off + 48);
      }
    }
  }

  const rawRecords = [];
  let pos = cdOffset;
  for (let i = 0; i < entryCount; i++) {
    if (pos + 46 > bytes.byteLength || view.getUint32(pos, true) !== SIG_CENTRAL_DIR) {
      break;
    }
    const method = view.getUint16(pos + 10, true);
    let compSize = view.getUint32(pos + 20, true);
    let uncompSize = view.getUint32(pos + 24, true);
    const nameLen = view.getUint16(pos + 28, true);
    const extraLen = view.getUint16(pos + 30, true);
    const commentLen = view.getUint16(pos + 32, true);
    let localOffset = view.getUint32(pos + 42, true);

    const nameBytes = bytes.subarray(pos + 46, pos + 46 + nameLen);
    let rawName = _utf8Decoder.decode(nameBytes).replace(/\\/g, '/').replace(/^\/+/, '');

    if (uncompSize === 0xffffffff || compSize === 0xffffffff || localOffset === 0xffffffff) {
      const z64 = parseZip64Extra(
        view,
        pos + 46 + nameLen,
        extraLen,
        uncompSize === 0xffffffff,
        compSize === 0xffffffff,
        localOffset === 0xffffffff,
      );
      if (z64.uncompSize != null) uncompSize = z64.uncompSize;
      if (z64.compSize != null) compSize = z64.compSize;
      if (z64.localOffset != null) localOffset = z64.localOffset;
    }

    pos += 46 + nameLen + extraLen + commentLen;

    // Skip directories and macOS Finder metadata files
    if (!rawName || rawName.endsWith('/')) continue;
    const parts = rawName.split('/');
    if (parts[0] === '__MACOSX' || parts.some(p => p === '.DS_Store' || p.startsWith('._'))) continue;

    rawRecords.push({ rawName, method, compSize, uncompSize, localOffset });
  }

  // Strip a single common top-level wrapper folder if every file sits inside it
  let stripPrefix = '';
  if (rawRecords.length > 0 && rawRecords.every(r => r.rawName.includes('/'))) {
    const firstRoot = rawRecords[0].rawName.split('/')[0];
    if (rawRecords.every(r => r.rawName.startsWith(`${firstRoot}/`))) {
      stripPrefix = `${firstRoot}/`;
    }
  }

  const entries = new Map();
  for (const rec of rawRecords) {
    const normPath = stripPrefix ? rec.rawName.slice(stripPrefix.length) : rec.rawName;
    if (!normPath) continue;

    let cachedBytes = null;
    const readBytes = async () => {
      if (cachedBytes) return cachedBytes;
      const lo = rec.localOffset;
      if (lo + 30 > bytes.byteLength || view.getUint32(lo, true) !== SIG_LOCAL_FILE) {
        throw new Error(`ZIP 条目损坏：${normPath}`);
      }
      const lNameLen = view.getUint16(lo + 26, true);
      const lExtraLen = view.getUint16(lo + 28, true);
      const dataStart = lo + 30 + lNameLen + lExtraLen;
      const dataEnd = dataStart + rec.compSize;
      if (dataEnd > bytes.byteLength) {
        throw new Error(`ZIP 数据越界：${normPath}`);
      }
      const slice = bytes.subarray(dataStart, dataEnd);
      if (rec.method === 0) {
        cachedBytes = slice;
      } else if (rec.method === 8) {
        cachedBytes = await inflateRawBytes(slice);
      } else {
        throw new Error(`不支持的 ZIP 压缩方式 (${rec.method})：${normPath}`);
      }
      return cachedBytes;
    };

    entries.set(normPath, {
      path: normPath,
      size: rec.uncompSize,
      readBytes,
      async readText() {
        return _utf8Decoder.decode(await readBytes());
      },
      async toBlobUrl(mime) {
        const b = await readBytes();
        return URL.createObjectURL(new Blob([b], { type: mime || guessMimeType(normPath) }));
      },
    });
  }

  return entries;
}
