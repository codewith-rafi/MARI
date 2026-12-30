import { useQuery } from "@tanstack/react-query";
import { ChevronDown, ChevronUp, Minus, Plus, ScanText } from "lucide-react";
import { type PDFDocumentProxy, type PDFPageProxy, RenderingCancelledException, TextLayer } from "pdfjs-dist";
import { type CSSProperties, memo, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { api } from "../api/client";
import type { BBox, DocumentElement, PageRegion } from "../api/types";
import { findQuoteOrCaption } from "../lib/find-quote";
import { humanise, percent } from "../lib/format";
import { openPdf } from "../lib/pdf";
import { ErrorNote } from "./ui";

export interface PdfTarget {
  /** Changing the key scrolls to the target again, even if it is the same place. */
  key: string;
  regions: PageRegion[];
  quote?: string;
}

const place = (box: BBox): CSSProperties => ({
  left: `${box.x0 * 100}%`,
  top: `${box.y0 * 100}%`,
  width: `${(box.x1 - box.x0) * 100}%`,
  height: `${(box.y1 - box.y0) * 100}%`,
});

const MARGIN = 12;
/** How far below the top edge a cited place is put. The page at this line is the one the toolbar names. */
const lead = (scroller: HTMLElement) => Math.min(120, scroller.clientHeight * 0.2);

export function PdfViewer({ paperId, target }: { paperId: string; target?: PdfTarget }) {
  const [opened, setOpened] = useState<{ paperId: string; pages: PDFPageProxy[] } | null>(null);
  const [failure, setFailure] = useState<{ paperId: string; error: unknown } | null>(null);
  const [attempt, setAttempt] = useState(0);
  const [width, setWidth] = useState(0);
  const [zoom, setZoom] = useState(1);
  const [current, setCurrent] = useState(1);
  const [parsed, setParsed] = useState(false);
  const [picked, setPicked] = useState<DocumentElement | null>(null);
  const scroller = useRef<HTMLDivElement>(null);
  const pages = opened?.paperId === paperId ? opened.pages : null;
  const error = failure?.paperId === paperId ? failure.error : null;

  useEffect(() => {
    let live = true;
    openPdf(paperId)
      .then((pdf: PDFDocumentProxy) => Promise.all(Array.from({ length: pdf.numPages }, (_, i) => pdf.getPage(i + 1))))
      .then((pages) => live && (setOpened({ paperId, pages }), setFailure(null)))
      .catch((error: unknown) => live && setFailure({ paperId, error }));
    return () => {
      live = false;
    };
  }, [paperId, attempt]);

  useLayoutEffect(() => {
    const element = scroller.current;
    if (!element) return;
    const measure = () => setWidth(Math.floor(element.clientWidth));
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(element);
    return () => observer.disconnect();
  }, []);

  const pageWidth = Math.max(200, width - 2 * MARGIN) * zoom;

  // Keep the same place on the page when the width or the zoom changes.
  const anchor = useRef({ page: 1, share: 0 });
  const go = useCallback((page: number, share = 0, above = 0) => {
    const element = scroller.current;
    const node = element?.querySelector<HTMLElement>(`[data-page="${page}"]`);
    if (element && node) element.scrollTop = node.offsetTop + node.offsetHeight * share - above;
  }, []);
  useLayoutEffect(() => {
    go(anchor.current.page, anchor.current.share);
  }, [pageWidth, go]);

  const region = target?.regions[0];
  const targetKey = target?.key;
  useEffect(() => {
    if (!pages || !region || !scroller.current) return;
    go(region.page, region.bbox.y0, lead(scroller.current));
    if (zoom > 1) scroller.current.scrollLeft = Math.max(0, region.bbox.x0 * pageWidth - 24);
    // Only a new target scrolls. Zooming must not pull the reader back.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pages, targetKey, go]);

  const onScroll = () => {
    const element = scroller.current;
    if (!element) return;
    const line = element.scrollTop + lead(element) + 2;
    for (const node of element.querySelectorAll<HTMLElement>("[data-page]")) {
      if (node.offsetTop + node.offsetHeight >= line) {
        setCurrent(Number(node.dataset.page));
        break;
      }
    }
    for (const node of element.querySelectorAll<HTMLElement>("[data-page]")) {
      if (node.offsetTop + node.offsetHeight > element.scrollTop) {
        anchor.current = { page: Number(node.dataset.page), share: (element.scrollTop - node.offsetTop) / node.offsetHeight };
        break;
      }
    }
  };

  const byPage = useMemo(() => {
    const map = new Map<number, BBox[]>();
    for (const r of target?.regions ?? []) map.set(r.page, [...(map.get(r.page) ?? []), r.bbox]);
    return map;
  }, [target]);

  return (
    <div className="pdf">
      <div className="pdf-bar" role="toolbar" aria-label="PDF controls">
        <button className="icon" onClick={() => go(current - 1)} disabled={!pages || current <= 1} aria-label="Previous page"><ChevronUp /></button>
        <button className="icon" onClick={() => go(current + 1)} disabled={!pages || current >= pages.length} aria-label="Next page"><ChevronDown /></button>
        <span className="pdf-page" aria-live="polite">{pages ? `Page ${current} of ${pages.length}` : "Opening…"}</span>
        <span className="spring" />
        <button className="icon" onClick={() => setZoom((z) => Math.max(0.5, z / 1.25))} disabled={zoom <= 0.5} aria-label="Zoom out"><Minus /></button>
        <button className="text" onClick={() => setZoom(1)} title="Fit to width">{percent(zoom)}</button>
        <button className="icon" onClick={() => setZoom((z) => Math.min(4, z * 1.25))} disabled={zoom >= 4} aria-label="Zoom in"><Plus /></button>
        <button className="text" aria-pressed={parsed} onClick={() => (setParsed(!parsed), setPicked(null))} title="Outline every block the parser found on the page"><ScanText />Parsed blocks</button>
      </div>
      <div className="pdf-scroll" ref={scroller} onScroll={onScroll} tabIndex={0} aria-label="PDF pages">
        {error ? <ErrorNote error={error} retry={() => (setFailure(null), setAttempt((n) => n + 1))} /> : null}
        {!pages && !error ? <div className="pdf-sheet waiting" style={{ width: pageWidth, height: pageWidth * 1.33 }} /> : null}
        {width > 0 && pages?.map((page) => (
          <Sheet key={page.pageNumber} paperId={paperId} page={page} width={pageWidth} boxes={byPage.get(page.pageNumber)} quote={target?.quote} parsed={parsed} picked={picked} onPick={setPicked} />
        ))}
      </div>
      {parsed ? (
        <div className="pdf-parsed" aria-live="polite">
          {picked ? (
            <>
              <strong>{picked.label ?? humanise(picked.kind)}</strong>
              <span className="quiet">
                {picked.section_path?.length ? ` in ${picked.section_path.join(" / ")}` : ""}
                {picked.text_match != null ? `. ${percent(picked.text_match)} of its words were also found by a second parser` : ""}
              </span>
              <p className="printed">{[picked.caption, picked.text].filter(Boolean).join("\n") || "No text was extracted from this block."}</p>
            </>
          ) : (
            <span className="quiet">Select a block to read the text the system extracted from it.</span>
          )}
        </div>
      ) : null}
    </div>
  );
}

interface SheetProps {
  paperId: string;
  page: PDFPageProxy;
  width: number;
  boxes?: BBox[];
  quote?: string;
  parsed: boolean;
  picked: DocumentElement | null;
  onPick: (element: DocumentElement) => void;
}

const Sheet = memo(function Sheet({ paperId, page, width, boxes, quote, parsed, picked, onPick }: SheetProps) {
  const holder = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const layer = useRef<HTMLDivElement>(null);
  const [near, setNear] = useState(false);
  const [textReady, setTextReady] = useState(0);
  const [broken, setBroken] = useState(false);
  const natural = useMemo(() => page.getViewport({ scale: 1 }), [page]);
  const scale = width / natural.width;
  const height = natural.height * scale;

  useEffect(() => {
    const node = holder.current;
    if (!node) return;
    const observer = new IntersectionObserver((entries) => setNear(entries.at(-1)?.isIntersecting ?? false), { root: node.parentElement, rootMargin: "800px 0px" });
    observer.observe(node);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    const surface = canvas.current;
    const text = layer.current;
    if (!near || !surface || !text) return;
    let live = true;
    // Large pages on dense screens would need huge canvases, so the pixel count is limited.
    const density = Math.min(window.devicePixelRatio || 1, 2, Math.sqrt(16_000_000 / (width * height)));
    const viewport = page.getViewport({ scale });
    surface.width = Math.floor(width * density);
    surface.height = Math.floor(height * density);
    const task = page.render({ canvas: surface, viewport, transform: [density, 0, 0, density, 0, 0] });
    task.promise.catch((error: unknown) => live && !(error instanceof RenderingCancelledException) && setBroken(true));
    text.replaceChildren();
    const textLayer = new TextLayer({ textContentSource: page.streamTextContent(), container: text, viewport });
    textLayer.render().then(
      () => live && setTextReady((n) => n + 1),
      () => undefined,
    );
    return () => {
      live = false;
      task.cancel();
      textLayer.cancel();
    };
  }, [near, page, scale, width, height]);

  // Mark the quoted words. If they cannot be found, the outline of the cited region still shows the place.
  const box = boxes?.[0];
  useEffect(() => {
    if (!near || !textReady || !quote || !box || !layer.current || typeof Highlight === "undefined") return;
    const range = findQuoteOrCaption(layer.current, quote, box);
    if (!range) return;
    const marks = CSS.highlights.get("quote") ?? new Highlight();
    marks.add(range);
    CSS.highlights.set("quote", marks);
    return () => void marks.delete(range);
  }, [near, textReady, quote, box]);

  const blocks = useQuery({
    queryKey: ["page", paperId, page.pageNumber],
    queryFn: ({ signal }) => api.page(paperId, page.pageNumber, signal),
    enabled: parsed && near,
    staleTime: Infinity,
  });

  return (
    <div ref={holder} className="pdf-sheet" data-page={page.pageNumber} style={{ width, height, "--total-scale-factor": scale, "--scale-factor": scale } as CSSProperties}>
      {near ? (
        <>
          <canvas ref={canvas} role="img" aria-label={`Page ${page.pageNumber}`} />
          <div ref={layer} className="textLayer" />
        </>
      ) : null}
      {broken ? <p className="pdf-broken">This page could not be drawn.</p> : null}
      {boxes?.map((b, i) => <div key={i} className="cited-region" style={place(b)} />)}
      {parsed && near
        ? blocks.data?.elements.map((e) => (
            <button key={e.element_id} className={`block block-${e.kind}`} aria-pressed={picked?.element_id === e.element_id} style={place(e.region.bbox)} onClick={() => onPick(e)}>
              <span>{e.label ?? humanise(e.kind)}</span>
            </button>
          ))
        : null}
      {parsed && near && blocks.error ? <div className="block-error"><ErrorNote error={blocks.error} /></div> : null}
    </div>
  );
});
