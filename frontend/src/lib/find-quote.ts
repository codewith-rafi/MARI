/** Finds a quotation in the text layer of a PDF page. */
import type { BBox } from "../api/types";

const KEEP = /[\p{L}\p{N}]/u;

/** Only letters and digits are compared: spacing, hyphens at line ends and quotation marks differ between parsers. */
export function letters(text: string): { text: string; at: number[] } {
  let out = "";
  const at: number[] = [];
  let index = 0;
  for (const char of text) {
    for (const folded of char.normalize("NFKC").toLowerCase()) {
      if (KEEP.test(folded)) {
        out += folded;
        for (let i = 0; i < folded.length; i++) at.push(index);
      }
    }
    index += char.length;
  }
  return { text: out, at };
}

export function findQuote(layer: HTMLElement, quote: string, region?: BBox): Range | null {
  const needle = letters(quote).text;
  if (needle.length < 3) return null;
  const walker = document.createTreeWalker(layer, NodeFilter.SHOW_TEXT);
  let page = "";
  const places: { node: Node; offset: number }[] = [];
  while (walker.nextNode()) {
    const node = walker.currentNode;
    const { text, at } = letters(node.textContent ?? "");
    page += text;
    for (const offset of at) places.push({ node, offset });
  }
  const box = layer.getBoundingClientRect();
  let first: Range | null = null;
  for (let start = page.indexOf(needle); start >= 0; start = page.indexOf(needle, start + 1)) {
    const from = places[start];
    const to = places[start + needle.length - 1];
    if (!from || !to) return first;
    const range = document.createRange();
    range.setStart(from.node, from.offset);
    range.setEnd(to.node, to.offset + 1);
    first ??= range;
    if (!region) return range;
    // The same words can appear twice on a page. Prefer the ones inside the cited region.
    const rect = range.getClientRects?.()[0];
    if (!rect || !box.width) return range;
    const x = (rect.x + rect.width / 2 - box.x) / box.width;
    const y = (rect.y + rect.height / 2 - box.y) / box.height;
    if (x >= region.x0 - 0.02 && x <= region.x1 + 0.02 && y >= region.y0 - 0.02 && y <= region.y1 + 0.02) return range;
  }
  return first;
}

/**
 * The words to mark for a quotation. A table's quotation is its caption followed by its rows, which a page does not
 * print as one run of words, so then only the caption is marked. Marking the rows that happen to be found would make
 * them look like the evidence. The outline of the region shows the whole table.
 */
export function findQuoteOrCaption(layer: HTMLElement, quote: string, region?: BBox): Range | null {
  const [caption = "", ...rows] = quote.split("\n");
  return findQuote(layer, quote, region) ?? (rows.length && letters(caption).text.length >= 12 ? findQuote(layer, caption, region) : null);
}
