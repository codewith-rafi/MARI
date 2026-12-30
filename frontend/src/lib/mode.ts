/** True only under `npm run sample`. A production build replaces this with `false` and drops the code behind it. */
export const SAMPLE = import.meta.env.MODE === "sample";
export const SAMPLE_NOTICE = "SAMPLE DATA. Every paper, answer and number here is invented. Do not cite or report it.";
export const exportNotice = SAMPLE ? SAMPLE_NOTICE : undefined;
/** Exported files carry the word in their name too, because a file outlives the page it came from. */
export const fileName = (name: string): string => (SAMPLE ? `SAMPLE-${name}` : name);
