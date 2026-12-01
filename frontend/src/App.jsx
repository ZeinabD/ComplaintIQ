import { useEffect, useRef, useState } from "react";
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  BrainCircuit,
  Check,
  Code2,
  Copy,
  Cpu,
  FileText,
  Loader2,
  ShieldCheck,
  Sparkles,
  Target,
  X,
} from "lucide-react";
import { analyzeComplaint, getModelInfo, getReady, normalizeResult } from "./services/api";

const MAX = 10000;
const MIN = 20;

const EXAMPLES = [
  {
    label: "Credit card",
    text: "I was charged a $39 late fee on my credit card even though I paid the full balance three days before the due date. I have bank proof of the payment. I called customer service twice and each time was told the fee would be removed, but it still appears on my statement and my interest rate was raised.",
  },
  {
    label: "Mortgage",
    text: "My mortgage servicer has misapplied my last three payments to the wrong account and now claims I am behind. I keep sending documents, but nobody can explain the escrow shortage, and they have started sending me default warning letters.",
  },
  {
    label: "Debt collection",
    text: "A collection agency keeps calling me at work about a debt I do not recognize. They refuse to send written validation of the debt and threatened to take legal action. I asked them to stop contacting me at my job.",
  },
];

const STEPS = [
  "Cleaning the text",
  "Extracting TF-IDF features",
  "Classifying the product",
  "Predicting the issue group",
];

const tone = (p) =>
  p >= 75
    ? { label: "High confidence", color: "#10b981", bar: "bg-emerald-500", chip: "bg-emerald-50 text-emerald-700" }
    : p >= 50
    ? { label: "Medium confidence", color: "#f59e0b", bar: "bg-amber-500", chip: "bg-amber-50 text-amber-700" }
    : { label: "Low confidence", color: "#f43f5e", bar: "bg-rose-500", chip: "bg-rose-50 text-rose-700" };

function useCountUp(target, duration = 1000) {
  const [value, setValue] = useState(0);
  useEffect(() => {
    let raf;
    const start = performance.now();
    const tick = (now) => {
      const p = Math.min((now - start) / duration, 1);
      setValue(target * (1 - Math.pow(1 - p, 3)));
      if (p < 1) raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [target, duration]);
  return value;
}

function Ring({ pct }) {
  const [on, setOn] = useState(false);
  const shown = useCountUp(pct);
  useEffect(() => {
    const t = setTimeout(() => setOn(true), 60);
    return () => clearTimeout(t);
  }, []);
  const c = 2 * Math.PI * 34;
  return (
    <div className="relative h-24 w-24 shrink-0">
      <svg viewBox="0 0 80 80" className="-rotate-90">
        <circle cx="40" cy="40" r="34" fill="none" stroke="#e2e8f0" strokeWidth="7" />
        <circle
          cx="40"
          cy="40"
          r="34"
          fill="none"
          stroke={tone(pct).color}
          strokeWidth="7"
          strokeLinecap="round"
          strokeDasharray={c}
          strokeDashoffset={on ? c * (1 - pct / 100) : c}
          style={{ transition: "stroke-dashoffset 1.1s cubic-bezier(.2,.8,.2,1)" }}
        />
      </svg>
      <span className="absolute inset-0 grid place-items-center text-lg font-bold">
        {shown.toFixed(0)}%
      </span>
    </div>
  );
}

function PredictionCard({ icon: Icon, label, value, pct, delay }) {
  return (
    <div
      className="animate-rise flex items-center justify-between gap-4 rounded-2xl border border-slate-200 bg-white p-5"
      style={{ animationDelay: `${delay}ms` }}
    >
      <div className="min-w-0">
        <div className="mb-2 flex items-center gap-2 text-sm text-slate-500">
          <Icon size={16} className="text-blue-600" />
          {label}
        </div>
        <p className="text-lg font-semibold leading-snug">{value}</p>
        {pct != null && (
          <span className={`mt-3 inline-block rounded-full px-2.5 py-1 text-xs font-medium ${tone(pct).chip}`}>
            {tone(pct).label}
          </span>
        )}
      </div>
      {pct != null && <Ring pct={pct} />}
    </div>
  );
}

function Results({ result, raw, info }) {
  const [showRaw, setShowRaw] = useState(false);
  const [showModel, setShowModel] = useState(false);
  const [copied, setCopied] = useState(false);

  const copy = async () => {
    const summary = `Product: ${result.product}\nIssue group: ${result.issue}`;
    try {
      await navigator.clipboard.writeText(summary);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      /* clipboard unavailable */
    }
  };

  const modelRows = info
    ? [
        ["Model", info.model_name ?? info.name],
        ["Version", info.model_version ?? info.version],
        ["Alias", info.alias ?? info.model_alias],
        ["Dataset", info.dataset_version],
      ].filter(([, v]) => v != null)
    : [];

  return (
    <div className="space-y-4">
      <PredictionCard icon={Activity} label="Predicted product" value={result.product} pct={result.productPct} delay={0} />
      <PredictionCard icon={ShieldCheck} label="Predicted issue group" value={result.issue} pct={result.issuePct} delay={120} />

      {result.top.length > 0 && (
        <div className="animate-rise rounded-2xl border border-slate-200 bg-white p-5" style={{ animationDelay: "240ms" }}>
          <p className="mb-4 text-sm font-medium text-slate-500">Most likely issue groups</p>
          <ul className="space-y-4">
            {result.top.map((t, i) => (
              <li key={t.label}>
                <div className="mb-1.5 flex justify-between gap-3 text-sm">
                  <span className={i === 0 ? "font-semibold" : "text-slate-600"}>{t.label}</span>
                  {t.pct != null && <span className="tabular-nums text-slate-500">{t.pct.toFixed(1)}%</span>}
                </div>
                <div className="h-2 overflow-hidden rounded-full bg-slate-100">
                  <div
                    className={`animate-bar h-full rounded-full ${i === 0 ? "bg-blue-600" : "bg-slate-300"}`}
                    style={{ width: `${t.pct ?? 0}%`, animationDelay: `${300 + i * 120}ms` }}
                  />
                </div>
              </li>
            ))}
          </ul>
        </div>
      )}

      <div className="flex flex-wrap gap-2">
        <button
          type="button"
          onClick={copy}
          className="inline-flex items-center gap-2 rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs font-medium text-slate-600 transition hover:border-blue-300 hover:text-blue-700"
        >
          {copied ? <Check size={14} /> : <Copy size={14} />}
          {copied ? "Copied" : "Copy result"}
        </button>
        <button
          type="button"
          onClick={() => setShowModel((s) => !s)}
          className="inline-flex items-center gap-2 rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs font-medium text-slate-600 transition hover:border-blue-300 hover:text-blue-700"
        >
          <Cpu size={14} />
          {showModel ? "Hide model details" : "Model details"}
        </button>
        <button
          type="button"
          onClick={() => setShowRaw((s) => !s)}
          className="inline-flex items-center gap-2 rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs font-medium text-slate-600 transition hover:border-blue-300 hover:text-blue-700"
        >
          <Code2 size={14} />
          {showRaw ? "Hide API response" : "Show API response"}
        </button>
      </div>
      {showModel && (
        <div className="animate-rise rounded-2xl border border-slate-200 bg-white p-5">
          <p className="mb-4 text-sm font-medium text-slate-500">Model behind this result</p>
          {modelRows.length ? (
            <dl className="space-y-3 text-sm">
              {modelRows.map(([k, v]) => (
                <div key={k} className="flex justify-between gap-3">
                  <dt className="text-slate-500">{k}</dt>
                  <dd className="truncate font-semibold">{String(v)}</dd>
                </div>
              ))}
            </dl>
          ) : (
            <p className="text-sm text-slate-500">Model details are unavailable.</p>
          )}
        </div>
      )}
      {showRaw && (
        <pre className="animate-rise max-h-64 overflow-auto rounded-xl bg-slate-900 p-4 text-xs leading-6 text-slate-100">
          {JSON.stringify(raw, null, 2)}
        </pre>
      )}
    </div>
  );
}

function LoadingPanel({ step }) {
  return (
    <div className="space-y-6">
      <ul className="space-y-3">
        {STEPS.map((s, i) => (
          <li
            key={s}
            className={`flex items-center gap-3 text-sm transition-opacity duration-300 ${i > step ? "opacity-30" : ""}`}
          >
            {i < step ? (
              <Check size={18} className="text-emerald-500" />
            ) : i === step ? (
              <Loader2 size={18} className="animate-spin text-blue-600" />
            ) : (
              <span className="h-[18px] w-[18px] rounded-full border border-slate-300" />
            )}
            <span className={i === step ? "font-medium text-slate-900" : "text-slate-500"}>{s}</span>
          </li>
        ))}
      </ul>
      <div className="space-y-3">
        <div className="skeleton h-24 rounded-2xl" />
        <div className="skeleton h-24 rounded-2xl" />
        <div className="skeleton h-28 rounded-2xl" />
      </div>
    </div>
  );
}

function StatusPill({ health }) {
  const map = {
    ready: ["Model ready", "border-emerald-200 bg-emerald-50 text-emerald-700", "bg-emerald-500"],
    down: ["Service offline", "border-rose-200 bg-rose-50 text-rose-700", "bg-rose-500"],
    checking: ["Connecting…", "border-slate-200 bg-slate-50 text-slate-600", "bg-slate-400"],
  };
  const [label, cls, dot] = map[health];
  return (
    <div className={`flex items-center gap-2 rounded-full border px-4 py-2 text-sm font-medium transition-colors ${cls}`}>
      <span className="relative flex h-2 w-2">
        {health === "ready" && <span className={`absolute inline-flex h-full w-full animate-ping rounded-full opacity-60 ${dot}`} />}
        <span className={`relative inline-flex h-2 w-2 rounded-full ${dot}`} />
      </span>
      {label}
    </div>
  );
}

export default function App() {
  const [text, setText] = useState("");
  const [status, setStatus] = useState("idle"); // idle | loading | success | error
  const [result, setResult] = useState(null);
  const [raw, setRaw] = useState(null);
  const [error, setError] = useState("");
  const [hint, setHint] = useState("");
  const [step, setStep] = useState(0);
  const [health, setHealth] = useState("checking");
  const [info, setInfo] = useState(null);
  const typer = useRef(null);

  // Poll /ready, load /model-info once.
  useEffect(() => {
    let alive = true;
    let gotInfo = false;
    const check = async () => {
      try {
        await getReady();
        if (!alive) return;
        setHealth("ready");
        if (!gotInfo) {
          gotInfo = true;
          getModelInfo()
            .then((i) => alive && setInfo(i))
            .catch(() => (gotInfo = false));
        }
      } catch {
        if (alive) setHealth("down");
      }
    };
    check();
    const id = setInterval(check, 15000);
    return () => {
      alive = false;
      clearInterval(id);
    };
  }, []);

  // Advance the "analyzing" steps while loading.
  useEffect(() => {
    if (status !== "loading") return;
    const id = setInterval(() => setStep((s) => Math.min(s + 1, STEPS.length - 1)), 650);
    return () => clearInterval(id);
  }, [status]);

  useEffect(() => () => clearInterval(typer.current), []);

  const fillExample = (example) => {
    clearInterval(typer.current);
    setHint("");
    setText("");
    let i = 0;
    typer.current = setInterval(() => {
      i += 3;
      setText(example.slice(0, i));
      if (i >= example.length) clearInterval(typer.current);
    }, 18);
  };

  const submit = async () => {
    const t = text.trim();
    if (t.length < MIN) {
      setHint(`Add a little more detail. Complaints need at least ${MIN} characters.`);
      return;
    }
    clearInterval(typer.current);
    setHint("");
    setError("");
    setStep(0);
    setStatus("loading");
    try {
      // Keep the loading view visible long enough to read the steps.
      const [data] = await Promise.all([analyzeComplaint(t), new Promise((r) => setTimeout(r, 1900))]);
      setRaw(data);
      setResult(normalizeResult(data));
      setStatus("success");
    } catch (e) {
      setError(e.message);
      setStatus("error");
    }
  };

  const clear = () => {
    clearInterval(typer.current);
    setText("");
    setHint("");
    setStatus("idle");
    setResult(null);
  };

  const loading = status === "loading";
  const usage = Math.min(100, (text.length / MAX) * 100);
  const infoChips = info
    ? [
        info.model_name ?? info.name,
        (info.model_version ?? info.version) != null && `v${info.model_version ?? info.version}`,
        (info.alias ?? info.model_alias) && `alias: ${info.alias ?? info.model_alias}`,
        info.dataset_version && `data ${info.dataset_version}`,
      ].filter(Boolean)
    : [];

  return (
    <div className="relative isolate min-h-screen text-slate-900">
      {/* Ambient background */}
      <div className="pointer-events-none fixed inset-0 -z-10 overflow-hidden">
        <div className="bg-grid absolute inset-0" />
        <div className="animate-drift absolute -left-24 -top-24 h-96 w-96 rounded-full bg-blue-300/30 blur-3xl" />
        <div className="animate-drift absolute -right-24 top-40 h-96 w-96 rounded-full bg-cyan-200/40 blur-3xl [animation-delay:-8s]" />
      </div>

      <header className="sticky top-0 z-30 border-b border-slate-200/70 bg-white/70 backdrop-blur">
        <div className="mx-auto flex max-w-7xl items-center justify-between px-6 py-4">
          <div className="flex items-center gap-3">
            <div className="rounded-xl bg-blue-600 p-2.5 text-white">
              <BrainCircuit size={25} />
            </div>
            <div>
              <h1 className="text-xl font-bold tracking-tight">ComplaintIQ</h1>
              <p className="text-xs text-slate-500">Financial Complaint Intelligence</p>
            </div>
          </div>
          <StatusPill health={health} />
        </div>
      </header>

      <main className="mx-auto max-w-7xl px-6 py-14">
        <section className="mx-auto mb-12 max-w-3xl text-center">
          <div className="mb-5 inline-flex items-center gap-2 rounded-full border border-blue-100 bg-blue-50 px-4 py-2 text-sm font-medium text-blue-700">
            <Sparkles size={16} />
            AI-powered complaint analysis
          </div>
          <h2 className="text-4xl font-bold leading-tight tracking-tight md:text-5xl">
            Understand financial complaints
            <span className="text-blue-600"> in seconds.</span>
          </h2>
          <p className="mx-auto mt-5 max-w-2xl text-lg leading-8 text-slate-500">
            Turn unstructured consumer complaints into a product and issue classification, with confidence scores you can read at a glance.
          </p>
        </section>

        <section className="grid items-start gap-8 lg:grid-cols-2">
          {/* Input */}
          <div className="rounded-2xl border border-slate-200 bg-white/90 p-7 shadow-sm backdrop-blur">
            <div className="mb-6 flex items-center justify-between gap-3">
              <div className="flex items-center gap-3">
                <div className="rounded-xl bg-blue-50 p-3 text-blue-600">
                  <FileText size={22} />
                </div>
                <div>
                  <h3 className="text-lg font-semibold">Complaint analyzer</h3>
                  <p className="text-sm text-slate-500">Paste or type a consumer complaint</p>
                </div>
              </div>
              {text && (
                <button
                  type="button"
                  onClick={clear}
                  disabled={loading}
                  className="inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-medium text-slate-500 transition hover:bg-slate-100 disabled:opacity-40"
                >
                  <X size={14} />
                  Clear
                </button>
              )}
            </div>

            <label htmlFor="complaint" className="mb-2 block text-sm font-medium text-slate-700">
              Complaint text
            </label>
            <textarea
              id="complaint"
              rows={9}
              maxLength={MAX}
              value={text}
              disabled={loading}
              onChange={(e) => {
                clearInterval(typer.current);
                setText(e.target.value);
                setHint("");
              }}
              onKeyDown={(e) => {
                if ((e.ctrlKey || e.metaKey) && e.key === "Enter" && !loading) submit();
              }}
              placeholder="Describe the financial complaint here…"
              className={`w-full resize-none rounded-xl border bg-slate-50 p-4 text-sm leading-7 outline-none transition focus:ring-4 disabled:opacity-60 ${
                hint ? "border-rose-300 focus:border-rose-400 focus:ring-rose-100" : "border-slate-200 focus:border-blue-500 focus:ring-blue-100"
              }`}
            />
            <div className="mt-2 h-1 overflow-hidden rounded-full bg-slate-100">
              <div className="h-full rounded-full bg-blue-500 transition-all duration-300" style={{ width: `${usage}%` }} />
            </div>
            <div className="mt-2 flex justify-between gap-4 text-xs text-slate-400">
              <span className={hint ? "text-rose-500" : ""}>{hint || "Ctrl + Enter to analyze"}</span>
              <span className="tabular-nums">
                {text.length.toLocaleString()} / {MAX.toLocaleString()}
              </span>
            </div>

            <button
              type="button"
              onClick={submit}
              disabled={loading}
              className="mt-6 flex w-full items-center justify-center gap-2 rounded-xl bg-blue-600 px-5 py-3.5 font-semibold text-white shadow-sm transition hover:bg-blue-700 active:scale-[0.99] disabled:cursor-not-allowed disabled:bg-blue-400"
            >
              {loading ? (
                <>
                  <Loader2 size={18} className="animate-spin" />
                  Analyzing…
                </>
              ) : (
                <>
                  Analyze complaint
                  <ArrowRight size={18} />
                </>
              )}
            </button>

            <div className="mt-5 border-t border-slate-100 pt-5">
              <p className="mb-3 text-sm font-medium text-slate-500">Try an example</p>
              <div className="flex flex-wrap gap-2">
                {EXAMPLES.map((ex) => (
                  <button
                    key={ex.label}
                    type="button"
                    disabled={loading}
                    onClick={() => fillExample(ex.text)}
                    className="rounded-full border border-slate-200 px-3 py-2 text-xs font-medium text-slate-600 transition hover:border-blue-300 hover:bg-blue-50 hover:text-blue-700 disabled:opacity-40"
                  >
                    {ex.label}
                  </button>
                ))}
              </div>
            </div>
          </div>

          {/* Results */}
          <div key={status} className="animate-rise min-h-[480px]">
            {status === "idle" && (
              <div className="flex min-h-[480px] flex-col items-center justify-center rounded-2xl border border-dashed border-slate-300 bg-white/70 p-8 text-center">
                <div className="mb-5 rounded-2xl bg-blue-50 p-5 text-blue-600">
                  <Target size={35} />
                </div>
                <h3 className="text-xl font-semibold">Your analysis will appear here</h3>
                <p className="mt-3 max-w-sm text-sm leading-6 text-slate-500">
                  Submit a complaint to see its predicted product, issue group, and how confident the model is.
                </p>
              </div>
            )}
            {loading && <LoadingPanel step={step} />}
            {status === "success" && result && <Results result={result} raw={raw} info={info} />}
            {status === "error" && (
              <div className="flex min-h-[480px] flex-col items-center justify-center rounded-2xl border border-rose-200 bg-rose-50/60 p-8 text-center">
                <div className="mb-5 rounded-2xl bg-rose-100 p-4 text-rose-600">
                  <AlertTriangle size={30} />
                </div>
                <h3 className="text-lg font-semibold">The analysis didn’t finish</h3>
                <p className="mt-2 max-w-sm text-sm leading-6 text-slate-600">{error}</p>
                <button
                  type="button"
                  onClick={submit}
                  className="mt-6 rounded-xl bg-white px-4 py-2.5 text-sm font-semibold text-slate-700 shadow-sm ring-1 ring-slate-200 transition hover:ring-blue-300"
                >
                  Try again
                </button>
              </div>
            )}
          </div>
        </section>

        <section className="mt-16">
          <h3 className="text-center text-xl font-bold">How ComplaintIQ works</h3>
          <div className="mt-8 grid gap-5 md:grid-cols-3">
            {[
              ["Submit", "Enter a consumer financial complaint."],
              ["Classify", "Two models read the narrative: one for the product, one for the issue group."],
              ["Review", "See each prediction with its confidence and the three closest issue groups."],
            ].map(([title, description], i) => (
              <div key={title} className="rounded-2xl border border-slate-200 bg-white/90 p-6">
                <span className="text-sm font-bold text-blue-600">{i + 1}</span>
                <h4 className="mt-3 font-semibold">{title}</h4>
                <p className="mt-2 text-sm leading-6 text-slate-500">{description}</p>
              </div>
            ))}
          </div>
        </section>
      </main>

      <footer className="border-t border-slate-200 bg-white/80 backdrop-blur">
        <div className="mx-auto flex max-w-7xl flex-col justify-between gap-3 px-6 py-6 text-sm text-slate-500 md:flex-row md:items-center">
          <p>Predictions are automated and may not always be correct.</p>
          {infoChips.length > 0 && (
            <div className="flex flex-wrap gap-2">
              {infoChips.map((c) => (
                <span key={c} className="rounded-full bg-slate-100 px-3 py-1 text-xs font-medium text-slate-600">
                  {c}
                </span>
              ))}
            </div>
          )}
        </div>
      </footer>
    </div>
  );
}
