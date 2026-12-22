// COCO 圧縮 RLE（pycocotools の rleFrString と同じ規則）のデコード。
"use strict";

function rleCounts(s) {
  const counts = [];
  let p = 0;
  while (p < s.length) {
    let x = 0, k = 0, more = 1;
    while (more) {
      const c = s.charCodeAt(p) - 48;
      x |= (c & 0x1f) << (5 * k);
      more = c & 0x20;
      p++; k++;
      if (!more && (c & 0x10)) x |= -1 << (5 * k);
    }
    if (counts.length > 2) x += counts[counts.length - 2];
    counts.push(x);
  }
  return counts;
}

// 行優先の Uint8Array（1=前景）を返す。RLE は列優先。
function rleDecode(rle) {
  const [h, w] = rle.size;
  const out = new Uint8Array(h * w);
  const counts = typeof rle.counts === "string" ? rleCounts(rle.counts) : rle.counts;
  let idx = 0;
  for (let i = 0; i < counts.length; i++) {
    const n = counts[i];
    if (i % 2 === 1) {
      for (let j = idx; j < idx + n; j++) {
        const x = (j / h) | 0, y = j - x * h;
        out[y * w + x] = 1;
      }
    }
    idx += n;
  }
  return { w, h, data: out };
}
