// VITE_API_URL points the app at another server. Without it, a production build calls the
// server that served the page (the container serves the frontend and the API together),
// and `npm run dev` calls localhost:8000.
const DEFAULT_API = import.meta.env.PROD ? "" : "http://localhost:8000";
const BASE = (import.meta.env.VITE_API_URL ?? DEFAULT_API).replace(/\/$/, "");

// Name of the JSON field your POST /predict expects. Change if yours differs.
const REQUEST_FIELD = "text";

async function request(path, options = {}) {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 20000);
  let res;
  try {
    res = await fetch(`${BASE}${path}`, { ...options, signal: controller.signal });
  } catch {
    throw new Error("Can't reach the analysis service. Check that the backend is running.");
  } finally {
    clearTimeout(timeout);
  }
  if (!res.ok) {
    let msg = `The service returned an error (${res.status}).`;
    try {
      const body = await res.json();
      const d = body.detail;
      if (typeof d === "string") msg = d;
      else if (Array.isArray(d) && d[0]?.msg) msg = d[0].msg;
    } catch {
      /* keep default message */
    }
    throw new Error(msg);
  }
  return res.json();
}

export const getReady = () => request("/ready");
export const getModelInfo = () => request("/model-info");
export const analyzeComplaint = (text) =>
  request("/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ [REQUEST_FIELD]: text }),
  });

const toPct = (v) => {
  const n = Number(v);
  if (v == null || !Number.isFinite(n)) return null;
  return Math.min(100, Math.max(0, n <= 1 ? n * 100 : n));
};

const first = (o, keys) => {
  for (const k of keys) if (o?.[k] != null) return o[k];
};

// Accepts several likely response shapes so the UI works before you tweak it.
// Compare with the "Raw response" panel in the UI and trim this if you like.
export function normalizeResult(raw) {
  const r = raw?.prediction ?? raw?.predictions ?? raw?.result ?? raw ?? {};
  const conf = first(r, ["confidence", "confidences", "confidence_scores", "scores"]);
  const hasConf = conf && typeof conf === "object";

  const topRaw = first(r, ["issue_top3", "top_3_issues", "top_three_issues", "top3_issues", "top_issues", "top_3"]) ?? [];
  const entries = Array.isArray(topRaw) ? topRaw : Object.entries(topRaw);
  const top = entries.slice(0, 3).map((e) => {
    if (Array.isArray(e)) return { label: String(e[0]), pct: toPct(e[1]) };
    if (e && typeof e === "object")
      return {
        label: String(first(e, ["issue_group", "issue", "label", "name"]) ?? "Unknown"),
        pct: toPct(first(e, ["confidence", "score", "probability"])),
      };
    return { label: String(e), pct: null };
  });

  return {
    product: first(r, ["product", "Product", "predicted_product"]) ?? "Unknown",
    issue: first(r, ["issue_group", "Issue group", "issue", "predicted_issue_group"]) ?? "Unknown",
    productPct: toPct(
      first(r, ["product_confidence", "confidence_product"]) ??
        (hasConf ? first(conf, ["product", "Product"]) : null)
    ),
    issuePct: toPct(
      first(r, ["issue_confidence", "issue_group_confidence", "confidence_issue"]) ??
        (hasConf ? first(conf, ["issue_group", "issue", "Issue group"]) : null)
    ),
    top,
  };
}
