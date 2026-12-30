import {
  AlertTriangle,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Code2,
  Eye,
  Loader2,
  Plus,
  Search,
  Table2,
  Trash2,
  X,
} from "lucide-react";
import { useMemo, useState } from "react";
import { inspectTokenLossMask, type TokenMaskInspection } from "../../trainApi";

interface EditableRow {
  index: number;
  kind: "sft" | "dpo" | "asr" | "generic";
  col1Label: string;
  col2Label: string;
  col1: string;
  col2: string;
  col3?: string;
  rawObj?: Record<string, unknown>;
}

function parseCsvLine(line: string, delim: string): string[] {
  const out: string[] = [];
  let cur = "";
  let inQuotes = false;
  for (let i = 0; i < line.length; i += 1) {
    const ch = line[i];
    if (inQuotes) {
      if (ch === '"' && line[i + 1] === '"') {
        cur += '"';
        i += 1;
      } else if (ch === '"') {
        inQuotes = false;
      } else {
        cur += ch;
      }
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === delim) {
      out.push(cur);
      cur = "";
    } else {
      cur += ch;
    }
  }
  out.push(cur);
  return out;
}

function escapeCsvCell(val: string, delim: string): string {
  if (val.includes('"') || val.includes(delim) || val.includes("\n") || val.includes("\r")) {
    return `"${val.replaceAll('"', '""')}"`;
  }
  return val;
}

function parseDatasetRows(
  raw: string,
  format: "jsonl" | "csv" | "tsv" | "md" | "txt",
): { rows: EditableRow[]; header?: string[]; parseable: boolean } {
  const lines = raw.split("\n").filter((l) => l.trim().length > 0);
  if (format === "csv" || format === "tsv") {
    const delim = format === "tsv" ? "\t" : ",";
    if (lines.length === 0) return { rows: [], header: ["question", "answer"], parseable: true };
    const header = parseCsvLine(lines[0], delim);
    const col1Label = header[0] || "prompt";
    const col2Label = header[1] || "completion";
    const rows: EditableRow[] = lines.slice(1).map((line, i) => {
      const cells = parseCsvLine(line, delim);
      return {
        index: i,
        kind: "sft",
        col1Label,
        col2Label,
        col1: cells[0] ?? "",
        col2: cells[1] ?? "",
        col3: cells[2],
      };
    });
    return { rows, header, parseable: true };
  }
  if (format === "jsonl") {
    const rows: EditableRow[] = [];
    for (let i = 0; i < lines.length; i += 1) {
      try {
        const obj = JSON.parse(lines[i]) as Record<string, unknown>;
        if (Array.isArray(obj.messages)) {
          const msgs = obj.messages as Array<{ role?: string; content?: string }>;
          const userMsg = msgs.find((m) => m.role === "user")?.content ?? "";
          const asstMsg = [...msgs].reverse().find((m) => m.role === "assistant")?.content ?? "";
          rows.push({
            index: i,
            kind: "sft",
            col1Label: "user",
            col2Label: "assistant",
            col1: userMsg,
            col2: asstMsg,
            rawObj: obj,
          });
        } else if (typeof obj.chosen === "string" && typeof obj.rejected === "string") {
          rows.push({
            index: i,
            kind: "dpo",
            col1Label: "prompt",
            col2Label: "chosen",
            col1: String(obj.prompt ?? ""),
            col2: obj.chosen,
            col3: obj.rejected,
            rawObj: obj,
          });
        } else if (typeof obj.audio === "string" && typeof obj.text === "string") {
          rows.push({
            index: i,
            kind: "asr",
            col1Label: "audio",
            col2Label: "transcript",
            col1: obj.audio,
            col2: obj.text,
            rawObj: obj,
          });
        } else {
          const keys = Object.keys(obj);
          const k1 = keys[0] ?? "input";
          const k2 = keys[1] ?? "output";
          rows.push({
            index: i,
            kind: "generic",
            col1Label: k1,
            col2Label: k2,
            col1: typeof obj[k1] === "string" ? (obj[k1] as string) : JSON.stringify(obj[k1] ?? ""),
            col2: typeof obj[k2] === "string" ? (obj[k2] as string) : JSON.stringify(obj[k2] ?? ""),
            rawObj: obj,
          });
        }
      } catch {
        return { rows: [], parseable: false };
      }
    }
    return { rows, parseable: true };
  }
  return { rows: [], parseable: false };
}

function serializeDatasetRows(
  rows: EditableRow[],
  format: "jsonl" | "csv" | "tsv" | "md" | "txt",
  header?: string[],
): string {
  if (format === "csv" || format === "tsv") {
    const delim = format === "tsv" ? "\t" : ",";
    const hdr = header && header.length >= 2 ? header : ["question", "answer"];
    const out = [hdr.map((c) => escapeCsvCell(c, delim)).join(delim)];
    for (const r of rows) {
      const cells = [r.col1, r.col2, ...(r.col3 !== undefined ? [r.col3] : [])];
      out.push(cells.map((c) => escapeCsvCell(c, delim)).join(delim));
    }
    return `${out.join("\n")}\n`;
  }
  if (format === "jsonl") {
    return `${rows
      .map((r) => {
        if (r.rawObj && Array.isArray(r.rawObj.messages)) {
          const msgs = (r.rawObj.messages as Array<{ role?: string; content?: string }>).map(
            (m) => ({ ...m }),
          );
          const uIdx = msgs.findIndex((m) => m.role === "user");
          if (uIdx >= 0) msgs[uIdx].content = r.col1;
          else msgs.push({ role: "user", content: r.col1 });
          let aIdx = -1;
          for (let i = msgs.length - 1; i >= 0; i -= 1) {
            if (msgs[i].role === "assistant") {
              aIdx = i;
              break;
            }
          }
          if (aIdx >= 0) msgs[aIdx].content = r.col2;
          else msgs.push({ role: "assistant", content: r.col2 });
          return JSON.stringify({ ...r.rawObj, messages: msgs });
        }
        if (r.kind === "dpo") {
          return JSON.stringify({
            ...(r.rawObj ?? {}),
            prompt: r.col1,
            chosen: r.col2,
            rejected: r.col3 ?? "",
          });
        }
        if (r.kind === "asr") {
          return JSON.stringify({
            ...(r.rawObj ?? {}),
            audio: r.col1,
            text: r.col2,
          });
        }
        return JSON.stringify({
          ...(r.rawObj ?? {}),
          [r.col1Label]: r.col1,
          [r.col2Label]: r.col2,
        });
      })
      .join("\n")}\n`;
  }
  return "";
}

function LengthHistogramSvg({
  approxTokens,
  maxSeqLen,
}: {
  approxTokens: number[];
  maxSeqLen: number;
}) {
  if (approxTokens.length === 0) return null;
  const maxVal = Math.max(...approxTokens, 16);
  const buckets = 10;
  const step = Math.max(1, Math.ceil(maxVal / buckets));
  const counts = new Array<number>(buckets).fill(0);
  for (const t of approxTokens) {
    const idx = Math.min(buckets - 1, Math.floor(t / step));
    counts[idx] += 1;
  }
  const peak = Math.max(...counts, 1);
  const overCap = approxTokens.filter((t) => t > maxSeqLen).length;
  return (
    <div className="rounded-xl border border-black/8 bg-white p-2.5 dark:border-white/10 dark:bg-[#1A1917]">
      <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2 text-[10px] text-[#6B6A64] dark:text-[#9E9C94]">
        <span>Approx. Token Length Distribution ({approxTokens.length} rows)</span>
        <span className="font-mono">
          max ~{maxVal} tok · cap {maxSeqLen}
          {overCap > 0 && (
            <span className="ml-1.5 font-semibold text-amber-600 dark:text-amber-400">
              ({overCap} near/over cap)
            </span>
          )}
        </span>
      </div>
      <div className="flex h-11 items-end gap-1">
        {counts.map((c, idx) => {
          const pct = Math.max(c > 0 ? 10 : 2, Math.round((c / peak) * 100));
          const bucketHigh = (idx + 1) * step;
          const warn = bucketHigh > maxSeqLen;
          return (
            <div
              key={idx}
              title={`~${idx * step}–${bucketHigh} tok: ${c} rows`}
              className="flex flex-1 flex-col items-center justify-end"
            >
              <div
                className={`w-full rounded-t-sm transition-all ${
                  warn ? "bg-amber-500/80" : "bg-[#D97757]/75"
                }`}
                style={{ height: `${pct}%` }}
              />
            </div>
          );
        })}
      </div>
    </div>
  );
}

interface DatasetTableInspectorProps {
  inlineData: string;
  inlineFormat: "jsonl" | "csv" | "tsv" | "md" | "txt";
  onInlineDataChange: (next: string) => void;
  modelDir: string;
  maxSeqLen?: number;
  onError?: (msg: string) => void;
}

export function DatasetTableInspector({
  inlineData,
  inlineFormat,
  onInlineDataChange,
  modelDir,
  maxSeqLen = 512,
  onError,
}: DatasetTableInspectorProps) {
  const [editorTab, setEditorTab] = useState<"table" | "raw">("table");
  const [search, setSearch] = useState("");
  const [page, setPage] = useState(0);
  const [inspectRowIdx, setInspectRowIdx] = useState<number | null>(null);
  const [inspectBusy, setInspectBusy] = useState(false);
  const [inspectReport, setInspectReport] = useState<TokenMaskInspection | null>(null);
  const [inspectErr, setInspectErr] = useState<string | null>(null);

  const parsed = useMemo(
    () => parseDatasetRows(inlineData, inlineFormat),
    [inlineData, inlineFormat],
  );
  const filteredRows = useMemo(() => {
    const q = search.trim().toLowerCase();
    if (!q) return parsed.rows;
    return parsed.rows.filter(
      (r) =>
        r.col1.toLowerCase().includes(q) ||
        r.col2.toLowerCase().includes(q) ||
        (r.col3 ?? "").toLowerCase().includes(q),
    );
  }, [parsed.rows, search]);

  const pageSize = 8;
  const totalPages = Math.max(1, Math.ceil(filteredRows.length / pageSize));
  const safePage = Math.min(page, totalPages - 1);
  const visibleRows = filteredRows.slice(safePage * pageSize, (safePage + 1) * pageSize);

  const approxTokens = useMemo(
    () =>
      parsed.rows.map((r) =>
        Math.max(4, Math.ceil((r.col1.length + r.col2.length + (r.col3?.length ?? 0)) / 3.6)),
      ),
    [parsed.rows],
  );

  const updateRow = (rowIndex: number, field: "col1" | "col2" | "col3", val: string) => {
    const nextRows = parsed.rows.map((r) => (r.index === rowIndex ? { ...r, [field]: val } : r));
    onInlineDataChange(serializeDatasetRows(nextRows, inlineFormat, parsed.header));
  };

  const deleteRow = (rowIndex: number) => {
    const nextRows = parsed.rows.filter((r) => r.index !== rowIndex);
    onInlineDataChange(serializeDatasetRows(nextRows, inlineFormat, parsed.header));
    if (inspectRowIdx === rowIndex) {
      setInspectRowIdx(null);
      setInspectReport(null);
    }
  };

  const addRow = () => {
    const template = parsed.rows[0];
    const nextRow: EditableRow = {
      index: parsed.rows.length,
      kind: template?.kind ?? "sft",
      col1Label: template?.col1Label ?? "prompt",
      col2Label: template?.col2Label ?? "completion",
      col1: "",
      col2: "",
      ...(template?.kind === "dpo" ? { col3: "" } : {}),
    };
    const nextRows = [...parsed.rows, nextRow];
    onInlineDataChange(serializeDatasetRows(nextRows, inlineFormat, parsed.header));
    setPage(Math.floor(nextRows.length / pageSize));
  };

  const handleInspectRow = async (row: EditableRow) => {
    if (!modelDir.trim()) {
      const msg = "Select a model preset or local model directory in Step 2 to inspect token loss masks.";
      setInspectErr(msg);
      onError?.(msg);
      return;
    }
    setInspectRowIdx(row.index);
    setInspectBusy(true);
    setInspectErr(null);
    try {
      const res = await inspectTokenLossMask({
        modelDir: modelDir.trim(),
        maxSeqLen,
        messages: [
          { role: "user", content: row.col1 },
          { role: "assistant", content: row.col2 },
        ],
      });
      setInspectReport(res);
    } catch (e) {
      setInspectReport(null);
      setInspectErr(e instanceof Error ? e.message : String(e));
    } finally {
      setInspectBusy(false);
    }
  };

  const canShowTable = parsed.parseable && (inlineFormat === "jsonl" || inlineFormat === "csv" || inlineFormat === "tsv");

  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="inline-flex rounded-lg border border-black/10 bg-[#FAF9F5] p-0.5 text-[11px] dark:border-white/12 dark:bg-[#141413]">
          <button
            type="button"
            disabled={!canShowTable}
            onClick={() => setEditorTab("table")}
            className={`inline-flex items-center gap-1 rounded-md px-2 py-0.5 font-medium transition disabled:opacity-40 ${
              editorTab === "table" && canShowTable
                ? "bg-white text-[#D97757] shadow-2xs dark:bg-[#242320]"
                : "text-[#6B6A64]"
            }`}
          >
            <Table2 className="h-3 w-3" />
            Table &amp; Inspector ({parsed.rows.length})
          </button>
          <button
            type="button"
            onClick={() => setEditorTab("raw")}
            className={`inline-flex items-center gap-1 rounded-md px-2 py-0.5 font-medium transition ${
              editorTab === "raw" || !canShowTable
                ? "bg-white text-[#D97757] shadow-2xs dark:bg-[#242320]"
                : "text-[#6B6A64]"
            }`}
          >
            <Code2 className="h-3 w-3" />
            Raw Text
          </button>
        </div>

        {editorTab === "table" && canShowTable && (
          <div className="flex items-center gap-1.5">
            <div className="relative">
              <Search className="pointer-events-none absolute top-1/2 left-2 h-3 w-3 -translate-y-1/2 text-[#7D7B74]" />
              <input
                value={search}
                onChange={(e) => {
                  setSearch(e.target.value);
                  setPage(0);
                }}
                placeholder="Filter rows…"
                className="w-36 rounded-lg border border-black/10 bg-[#FAF9F5] py-0.5 pr-2 pl-6 text-[11px] outline-none focus:border-[#D97757] dark:border-white/12 dark:bg-[#141413]"
              />
            </div>
            <button
              type="button"
              onClick={addRow}
              className="inline-flex items-center gap-1 rounded-lg border border-black/10 bg-[#FAF9F5] px-2 py-0.5 text-[11px] font-medium hover:border-[#D97757] hover:text-[#D97757] dark:border-white/12 dark:bg-[#141413]"
            >
              <Plus className="h-3 w-3" />
              Row
            </button>
          </div>
        )}
      </div>

      {editorTab === "raw" || !canShowTable ? (
        <textarea
          value={inlineData}
          onChange={(e) => onInlineDataChange(e.target.value)}
          rows={5}
          className="w-full rounded-xl border border-black/10 bg-[#FAF9F5] p-2.5 font-mono text-xs text-[#141413] outline-none focus:border-[#D97757] dark:border-white/12 dark:bg-[#141413] dark:text-[#F4F3EE]"
        />
      ) : (
        <div className="space-y-2">
          <LengthHistogramSvg approxTokens={approxTokens} maxSeqLen={maxSeqLen} />

          <div className="overflow-x-auto rounded-xl border border-black/10 bg-[#FAF9F5] dark:border-white/10 dark:bg-[#141413]">
            <table className="w-full border-collapse text-left text-[11px]">
              <thead>
                <tr className="border-b border-black/8 text-[10px] uppercase tracking-wider text-[#7D7B74] dark:border-white/10">
                  <th className="w-8 px-2 py-1.5">#</th>
                  <th className="px-2 py-1.5">{parsed.rows[0]?.col1Label ?? "Input"}</th>
                  <th className="px-2 py-1.5">{parsed.rows[0]?.col2Label ?? "Target"}</th>
                  {parsed.rows[0]?.kind === "dpo" && <th className="px-2 py-1.5">Rejected</th>}
                  <th className="w-16 px-2 py-1.5 text-right">Tools</th>
                </tr>
              </thead>
              <tbody>
                {visibleRows.map((row) => (
                  <tr
                    key={row.index}
                    className={`border-b border-black/5 last:border-b-0 dark:border-white/5 ${
                      inspectRowIdx === row.index ? "bg-[#D97757]/8" : ""
                    }`}
                  >
                    <td className="px-2 py-1 font-mono text-[10px] text-[#7D7B74]">
                      {row.index + 1}
                    </td>
                    <td className="px-1.5 py-1">
                      <input
                        value={row.col1}
                        onChange={(e) => updateRow(row.index, "col1", e.target.value)}
                        className="w-full min-w-[140px] rounded border border-transparent bg-transparent px-1.5 py-0.5 font-mono text-[11px] text-[#141413] outline-none focus:border-[#D97757] focus:bg-white dark:text-[#F4F3EE] dark:focus:bg-[#1A1917]"
                      />
                    </td>
                    <td className="px-1.5 py-1">
                      <input
                        value={row.col2}
                        onChange={(e) => updateRow(row.index, "col2", e.target.value)}
                        className="w-full min-w-[140px] rounded border border-transparent bg-transparent px-1.5 py-0.5 font-mono text-[11px] text-[#141413] outline-none focus:border-[#D97757] focus:bg-white dark:text-[#F4F3EE] dark:focus:bg-[#1A1917]"
                      />
                    </td>
                    {parsed.rows[0]?.kind === "dpo" && (
                      <td className="px-1.5 py-1">
                        <input
                          value={row.col3 ?? ""}
                          onChange={(e) => updateRow(row.index, "col3", e.target.value)}
                          className="w-full min-w-[120px] rounded border border-transparent bg-transparent px-1.5 py-0.5 font-mono text-[11px] text-[#141413] outline-none focus:border-[#D97757] focus:bg-white dark:text-[#F4F3EE] dark:focus:bg-[#1A1917]"
                        />
                      </td>
                    )}
                    <td className="px-2 py-1 text-right whitespace-nowrap">
                      <button
                        type="button"
                        onClick={() => void handleInspectRow(row)}
                        title="Inspect exact chat-template token loss mask for this row"
                        className="mr-1 rounded p-1 text-[#6B6A64] hover:bg-[#D97757]/15 hover:text-[#D97757]"
                      >
                        <Eye className="h-3.5 w-3.5" />
                      </button>
                      <button
                        type="button"
                        onClick={() => deleteRow(row.index)}
                        title="Delete row"
                        className="rounded p-1 text-[#6B6A64] hover:bg-red-500/15 hover:text-red-600"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {totalPages > 1 && (
            <div className="flex items-center justify-between text-[11px] text-[#6B6A64] dark:text-[#9E9C94]">
              <span>
                Page {safePage + 1} / {totalPages} ({filteredRows.length} rows)
              </span>
              <div className="flex items-center gap-1">
                <button
                  type="button"
                  disabled={safePage === 0}
                  onClick={() => setPage((p) => Math.max(0, p - 1))}
                  className="rounded-md border border-black/10 p-1 disabled:opacity-35 dark:border-white/12"
                >
                  <ChevronLeft className="h-3.5 w-3.5" />
                </button>
                <button
                  type="button"
                  disabled={safePage >= totalPages - 1}
                  onClick={() => setPage((p) => Math.min(totalPages - 1, p + 1))}
                  className="rounded-md border border-black/10 p-1 disabled:opacity-35 dark:border-white/12"
                >
                  <ChevronRight className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>
          )}

          {/* Embedded Row-Level Token Loss-Mask Microscope */}
          {inspectRowIdx !== null && (
            <div className="space-y-2 rounded-xl border border-[#D97757]/30 bg-white p-3 text-xs dark:bg-[#1A1917]">
              <div className="flex items-center justify-between">
                <span className="inline-flex items-center gap-1.5 font-semibold text-[#141413] dark:text-[#F4F3EE]">
                  {inspectBusy ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin text-[#D97757]" />
                  ) : (
                    <Eye className="h-3.5 w-3.5 text-[#D97757]" />
                  )}
                  Row #{inspectRowIdx + 1} Token Loss-Mask Microscope
                </span>
                <button
                  type="button"
                  onClick={() => {
                    setInspectRowIdx(null);
                    setInspectReport(null);
                    setInspectErr(null);
                  }}
                  className="rounded p-0.5 text-[#7D7B74] hover:bg-black/8"
                >
                  <X className="h-3.5 w-3.5" />
                </button>
              </div>
              {inspectErr && (
                <div className="rounded-lg bg-red-500/10 px-2.5 py-1.5 text-[11px] text-red-700 dark:text-red-300">
                  {inspectErr}
                </div>
              )}
              {inspectReport && (
                <div className="space-y-1.5">
                  <div className="flex flex-wrap items-center gap-2.5 font-mono text-[10px] text-[#4A4945] dark:text-[#C5C3BB]">
                    <span>Total: {inspectReport.totalTokens}</span>
                    <span className="text-emerald-700 dark:text-emerald-300">
                      Supervised: {inspectReport.supervisedTokens} (
                      {(inspectReport.supervisedRatio * 100).toFixed(0)}%)
                    </span>
                    <span>Masked: {inspectReport.maskedTokens}</span>
                    {inspectReport.truncatedTokens > 0 && (
                      <span className="text-red-600 dark:text-red-400">
                        Truncated: {inspectReport.truncatedTokens}
                      </span>
                    )}
                    <span className="inline-flex items-center gap-1">
                      {inspectReport.eosSupervised && !inspectReport.eosTruncated ? (
                        <>
                          <CheckCircle2 className="h-3 w-3 text-emerald-600" />
                          EOS OK
                        </>
                      ) : (
                        <>
                          <AlertTriangle className="h-3 w-3 text-amber-600" />
                          EOS {inspectReport.eosTruncated ? "truncated" : "unsupervised"}
                        </>
                      )}
                    </span>
                  </div>
                  <div className="flex max-h-36 flex-wrap gap-1 overflow-y-auto rounded-lg border border-black/8 bg-[#FAF9F5] p-2 font-mono text-[10px] dark:border-white/10 dark:bg-[#141413]">
                    {inspectReport.tokens.map((t) => (
                      <span
                        key={t.position}
                        title={`#${t.position} id=${t.tokenId}${t.isEos ? " (EOS)" : ""}`}
                        className={`rounded px-1 py-0.5 ${
                          t.truncated
                            ? "bg-red-500/20 text-red-700 line-through dark:text-red-300"
                            : t.supervised
                              ? "bg-emerald-500/20 text-emerald-800 dark:text-emerald-200"
                              : "bg-black/6 text-[#6B6A64] dark:bg-white/8 dark:text-[#9E9C94]"
                        }`}
                      >
                        {t.text === "" ? `<${t.tokenId}>` : t.text}
                        {t.isEos ? " [EOS]" : ""}
                      </span>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
