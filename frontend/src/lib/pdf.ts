import { getDocument, GlobalWorkerOptions, type PDFDocumentProxy } from "pdfjs-dist";
import workerUrl from "pdfjs-dist/build/pdf.worker.min.mjs?url";
import { api } from "../api/client";

GlobalWorkerOptions.workerSrc = workerUrl;
const assets = `${import.meta.env.BASE_URL}pdfjs/`;

const open = new Map<string, Promise<PDFDocumentProxy>>();
const KEEP = 3;

/** Open a paper. The last few stay in memory, so moving between citations does not load a file again. */
export function openPdf(paperId: string): Promise<PDFDocumentProxy> {
  let document = open.get(paperId);
  open.delete(paperId);
  if (!document) {
    document = api.pdf(paperId).then(
      (data) =>
        getDocument({
          data,
          cMapUrl: `${assets}cmaps/`,
          standardFontDataUrl: `${assets}standard_fonts/`,
          wasmUrl: `${assets}wasm/`,
          iccUrl: `${assets}iccs/`,
        }).promise,
    );
    document.catch(() => open.delete(paperId));
  }
  open.set(paperId, document);
  for (const [oldest, old] of open) {
    if (open.size <= KEEP) break;
    open.delete(oldest);
    // Give a viewer that is just closing time to stop drawing first.
    old.then((d) => setTimeout(() => void d.loadingTask.destroy(), 2000)).catch(() => undefined);
  }
  return document;
}
