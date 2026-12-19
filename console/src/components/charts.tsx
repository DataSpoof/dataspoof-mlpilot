import { Area, AreaChart, Bar, BarChart, CartesianGrid, ComposedChart, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis,
  ReferenceLine } from "recharts";
import { C } from "./ui";

const axis = { stroke: "#9a9db3", fontSize: 11.5, tickLine: false, axisLine: false } as const;
const grid = <CartesianGrid stroke="#eef0f6" strokeDasharray="3 4" vertical={false} />;
const tip = {
  contentStyle: { borderRadius: 12, border: "1px solid #e6e8f2", fontSize: 12, padding: "8px 12px", boxShadow: "0 12px 28px -10px rgba(15,17,38,.25)" },
  labelStyle: { fontWeight: 600, color: "#0f1126", marginBottom: 2 },
};

export type Series = { key: string; label: string; color: string; dashed?: boolean };

/** Smooth area / line series over category labels (days, hours ...). */
export function AreaLines({ labels, series, data, height = 200, yFormat, area = true, yDomain, dots = true, refLine, yWidth = 44 }: {
  labels: string[]; series: Series[]; data: Record<string, (number | null)[]>; height?: number; yFormat?: (v: number) => string;
  area?: boolean; yDomain?: [number | string, number | string]; dots?: boolean; refLine?: { y: number; color: string }; yWidth?: number;
}) {
  const rows = labels.map((l, i) => Object.fromEntries([["x", l], ...series.map((s) => [s.key, data[s.key]?.[i] ?? null])]));
  return (
    <div style={{ height }}>
      <ResponsiveContainer>
        <AreaChart data={rows} margin={{ top: 6, right: 8, bottom: 0, left: -2 }}>
          <defs>
            {series.map((s) => (
              <linearGradient key={s.key} id={`g-${s.key}`} x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor={s.color} stopOpacity={area ? 0.28 : 0} />
                <stop offset="100%" stopColor={s.color} stopOpacity={0} />
              </linearGradient>
            ))}
          </defs>
          {grid}
          <XAxis dataKey="x" {...axis} interval="preserveStartEnd" minTickGap={14} />
          <YAxis {...axis} width={yWidth} tickFormatter={yFormat} domain={yDomain} />
          <Tooltip {...tip} formatter={(v: any) => (typeof v === "number" ? (yFormat ? yFormat(v) : v.toLocaleString()) : v)} />
          {refLine && <ReferenceLine y={refLine.y} stroke={refLine.color} strokeDasharray="4 4" />}
          {series.map((s) => (
            <Area key={s.key} type="monotone" dataKey={s.key} name={s.label} stroke={s.color} strokeWidth={2} fill={`url(#g-${s.key})`}
              strokeDasharray={s.dashed ? "5 4" : undefined} connectNulls isAnimationActive={false}
              dot={dots ? { r: 3, fill: s.color, strokeWidth: 0 } : false} activeDot={{ r: 4 }} />
          ))}
        </AreaChart>
      </ResponsiveContainer>
    </div>
  );
}

export function StackedBars({ labels, series, data, height = 200, yFormat, stacked = true, barSize = 22 }: {
  labels: string[]; series: Series[]; data: Record<string, (number | null)[]>; height?: number; yFormat?: (v: number) => string;
  stacked?: boolean; barSize?: number;
}) {
  const rows = labels.map((l, i) => Object.fromEntries([["x", l], ...series.map((s) => [s.key, data[s.key]?.[i] ?? 0])]));
  return (
    <div style={{ height }}>
      <ResponsiveContainer>
        <BarChart data={rows} margin={{ top: 6, right: 6, bottom: 0, left: -8 }} barSize={barSize}>
          {grid}
          <XAxis dataKey="x" {...axis} />
          <YAxis {...axis} width={44} tickFormatter={yFormat} />
          <Tooltip {...tip} cursor={{ fill: "#f0f1f7" }} formatter={(v: any) => (typeof v === "number" ? (yFormat ? yFormat(v) : v.toLocaleString()) : v)} />
          {series.map((s, i) => (
            <Bar key={s.key} dataKey={s.key} name={s.label} stackId={stacked ? "a" : undefined} fill={s.color} isAnimationActive={false}
              radius={stacked ? (i === series.length - 1 ? [3, 3, 0, 0] : [0, 0, 0, 0]) : [3, 3, 0, 0]} />
          ))}
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

/** Two densities on a shared numeric axis (training baseline vs production). */
export function Density({ x, a, b, height = 190, aLabel = "Training (Baseline)", bLabel = "Production (Current)", xFormat, xLabel }: {
  x: number[]; a: number[]; b: number[]; height?: number; aLabel?: string; bLabel?: string; xFormat?: (v: number) => string; xLabel?: string;
}) {
  const rows = x.map((v, i) => ({ x: v, a: a[i] ?? 0, b: b[i] ?? 0 }));
  return (
    <div style={{ height }}>
      <ResponsiveContainer>
        <AreaChart data={rows} margin={{ top: 6, right: 10, bottom: xLabel ? 14 : 0, left: -4 }}>
          <defs>
            <linearGradient id="da" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stopColor={C.blue} stopOpacity={0.35} /><stop offset="100%" stopColor={C.blue} stopOpacity={0.03} /></linearGradient>
            <linearGradient id="db" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stopColor={C.purple} stopOpacity={0.35} /><stop offset="100%" stopColor={C.purple} stopOpacity={0.03} /></linearGradient>
          </defs>
          {grid}
          <XAxis dataKey="x" type="number" domain={["dataMin", "dataMax"]} {...axis} tickFormatter={xFormat}
            label={xLabel ? { value: xLabel, position: "insideBottom", offset: -8, fontSize: 12, fill: "#334155" } : undefined} />
          <YAxis {...axis} width={50} tickFormatter={(v) => (v < 0.01 ? v.toExponential(0) : v.toFixed(2))} />
          <Tooltip {...tip} labelFormatter={(v: any) => (xFormat ? xFormat(v) : v)} formatter={(v: any) => (typeof v === "number" ? v.toPrecision(3) : v)} />
          <Area type="monotone" dataKey="a" name={aLabel} stroke={C.blue} strokeWidth={2} fill="url(#da)" isAnimationActive={false} />
          <Area type="monotone" dataKey="b" name={bLabel} stroke={C.purple} strokeWidth={2} fill="url(#db)" isAnimationActive={false} />
        </AreaChart>
      </ResponsiveContainer>
    </div>
  );
}

/** Bars on the left axis with a line on the right axis. */
export function BarLine({ labels, bars, line, height = 220, barLabel, lineLabel, barColor = C.blue, lineColor = C.violet, barFormat, lineFormat }: {
  labels: string[]; bars: (number | null)[]; line: (number | null)[]; height?: number; barLabel: string; lineLabel: string;
  barColor?: string; lineColor?: string; barFormat?: (v: number) => string; lineFormat?: (v: number) => string;
}) {
  const rows = labels.map((l, i) => ({ x: l, bar: bars[i] ?? 0, line: line[i] ?? null }));
  return (
    <div style={{ height }}>
      <ResponsiveContainer>
        <ComposedChart data={rows} margin={{ top: 6, right: 0, bottom: 0, left: -6 }}>
          {grid}
          <XAxis dataKey="x" {...axis} />
          <YAxis yAxisId="l" {...axis} width={48} tickFormatter={barFormat} />
          <YAxis yAxisId="r" orientation="right" {...axis} width={40} tickFormatter={lineFormat} />
          <Tooltip {...tip} />
          <Bar yAxisId="l" dataKey="bar" name={barLabel} fill={barColor} barSize={26} radius={[3, 3, 0, 0]} isAnimationActive={false} />
          <Line yAxisId="r" type="monotone" dataKey="line" name={lineLabel} stroke={lineColor} strokeWidth={2} dot={{ r: 3.5, fill: lineColor }} isAnimationActive={false} />
        </ComposedChart>
      </ResponsiveContainer>
    </div>
  );
}

/** Two lines on separate axes (latency vs throughput). */
export function DualLines({ labels, a, b, aLabel, bLabel, aColor = C.blue, bColor = C.violet, height = 190, aFormat, bFormat }: {
  labels: string[]; a: (number | null)[]; b: (number | null)[]; aLabel: string; bLabel: string; aColor?: string; bColor?: string;
  height?: number; aFormat?: (v: number) => string; bFormat?: (v: number) => string;
}) {
  const rows = labels.map((l, i) => ({ x: l, a: a[i] ?? null, b: b[i] ?? null }));
  return (
    <div style={{ height }}>
      <ResponsiveContainer>
        <LineChart data={rows} margin={{ top: 6, right: 0, bottom: 0, left: -6 }}>
          {grid}
          <XAxis dataKey="x" {...axis} />
          <YAxis yAxisId="a" {...axis} width={46} tickFormatter={aFormat} />
          <YAxis yAxisId="b" orientation="right" {...axis} width={44} tickFormatter={bFormat} />
          <Tooltip {...tip} />
          <Line yAxisId="a" type="monotone" dataKey="a" name={aLabel} stroke={aColor} strokeWidth={2} dot={{ r: 3 }} connectNulls isAnimationActive={false} />
          <Line yAxisId="b" type="monotone" dataKey="b" name={bLabel} stroke={bColor} strokeWidth={2} dot={{ r: 3 }} connectNulls isAnimationActive={false} />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}

/** ROC curves (one per model) with the diagonal. */
export function RocChart({ curves, height = 210 }: { curves: { label: string; color: string; fpr: number[]; tpr: number[] }[]; height?: number }) {
  const xs = Array.from(new Set(curves.flatMap((c) => c.fpr))).sort((p, q) => p - q);
  const interp = (c: { fpr: number[]; tpr: number[] }, x: number) => {
    for (let i = 1; i < c.fpr.length; i++) if (c.fpr[i] >= x) {
      const [x0, x1, y0, y1] = [c.fpr[i - 1], c.fpr[i], c.tpr[i - 1], c.tpr[i]];
      return x1 === x0 ? y1 : y0 + ((y1 - y0) * (x - x0)) / (x1 - x0);
    }
    return 1;
  };
  const rows = xs.map((x) => Object.fromEntries([["x", x], ...curves.map((c, i) => [`c${i}`, interp(c, x)])]));
  return (
    <div style={{ height }}>
      <ResponsiveContainer>
        <LineChart data={rows} margin={{ top: 6, right: 10, bottom: 14, left: 0 }}>
          <CartesianGrid stroke="#eef2f7" />
          <XAxis dataKey="x" type="number" domain={[0, 1]} {...axis} label={{ value: "False Positive Rate", position: "insideBottom", offset: -8, fontSize: 12, fill: "#334155" }} />
          <YAxis domain={[0, 1]} {...axis} width={34} label={{ value: "True Positive Rate", angle: -90, position: "insideLeft", offset: 12, fontSize: 11, fill: "#334155" }} />
          <Tooltip {...tip} labelFormatter={(v: any) => `FPR ${Number(v).toFixed(2)}`} formatter={(v: any) => Number(v).toFixed(3)} />
          <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]} stroke="#cbd5e1" strokeDasharray="4 4" />
          {curves.map((c, i) => <Line key={i} dataKey={`c${i}`} name={c.label} stroke={c.color} strokeWidth={2} dot={false} isAnimationActive={false} />)}
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}
